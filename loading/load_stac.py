#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 27 16:03:56 2026

@author: vpremier
"""

import os
import geopandas as gpd
import numpy as np
import re
from pyproj import CRS
import time
import logging
import rasterio as rio
import pystac_client
from shapely.geometry import box
from shapely.geometry import mapping
from rasterio.enums import Resampling
from rasterio.session import AWSSession
from rasterio.vrt import WarpedVRT
from urllib3 import Retry
from pystac_client.stac_api_io import StacApiIO
from affine import Affine   
import boto3
import stackstac


from loading.utils_stac import *
from loading.solar_angles import save_solar_angles, attach_solar_angles, load_s2_solar_angle_grids
# from utils_stac import *


def _numeric_nodata(value):
    if value is None or "nan" in str(value).lower():
        return np.nan
    return float(value)


def search_sentinel2_items(cat, params):
    """Execute the Sentinel-2 STAC item search for profiling and reuse."""
    return list(cat.search(**params).items_as_dicts())



# clms_urban-atlas_land-cover-use_europe_V025ha_vector_static_v01
# clms_urban-atlas_street-tree-layer_europe_V005ha_vector_static_v01
# cop-dem-eea-10-laea-tif
# cop-dem-glo-30-dged-cog
        
# collection = "cop-dem-glo-30-dged-cog"

def load_with_retry(data, max_retries=20, wait_seconds=2):
    """Materialize a lazy xarray object with retry/backoff handling."""
    for attempt in range(max_retries):
        try:
            data.load()
            return True
        except Exception as error:
            print(
                f"STAC DataArray load failed "
                f"(attempt {attempt + 1}/{max_retries}): {error}"
            )
            if attempt < max_retries - 1:
                time.sleep(wait_seconds)
            else:
                raise



def save_stac_bands(data, outdir, scene_id, transform, crs, ow=False, suffix=""):
    """Write a materialized STAC DataArray one GeoTIFF per band."""
    output_dir = os.path.join(outdir, scene_id)
    os.makedirs(output_dir, exist_ok=True)
    height = len(data.y)
    width = len(data.x)
    for band_name in data.band.values:
        band_name = str(band_name)
        out_path = os.path.join(
            output_dir, f"{scene_id}_{band_name}{'_' + suffix if suffix else ''}.tif"
        )
        if os.path.exists(out_path) and not ow:
            print(f"Skipping {out_path} (already exists)")
            continue
        band_data = np.squeeze(
            data.sel(band=band_name).values.astype("float32")
        )
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "float32",
            "crs": crs,
            "transform": transform,
            "nodata": data.attrs.get("no_data_value", np.nan),
        }
        with rio.open(out_path, "w", **profile) as destination:
            destination.write(band_data, 1)
        print(f"Saved {out_path}")



def setup_cdse_credentials():
    session = boto3.Session(profile_name="cdse")
    creds = session.get_credentials().get_frozen_credentials()

    # Remove settings belonging to USGS/Amazon S3.
    os.environ.pop("AWS_REQUEST_PAYER", None)

    os.environ["AWS_ACCESS_KEY_ID"] = creds.access_key
    os.environ["AWS_SECRET_ACCESS_KEY"] = creds.secret_key

    if creds.token:
        os.environ["AWS_SESSION_TOKEN"] = creds.token
    else:
        os.environ.pop("AWS_SESSION_TOKEN", None)

    os.environ["AWS_REGION"] = "default"
    os.environ["AWS_DEFAULT_REGION"] = "default"
    os.environ["AWS_S3_ENDPOINT"] = "eodata.dataspace.copernicus.eu"
    os.environ["AWS_HTTPS"] = "YES"
    os.environ["AWS_VIRTUAL_HOSTING"] = "FALSE"
    
        
    # trying to get 429s under control
    os.environ["GDAL_HTTP_MAX_RETRY"] = "5"
    os.environ["GDAL_HTTP_RETRY_DELAY"] = "1"
    os.environ["GDAL_HTTP_TCP_KEEPALIVE"] = "YES"
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".jp2,.tif,.tiff"
    os.environ["VSI_CACHE"] = "TRUE"
    os.environ["VSI_CACHE_SIZE"] = "67108864"

    return creds



def load_cdse_collection(collection, outdir, resolution=None, img4ext = None, 
                            extent_target=None, epsg_target=None, 
                            reproj_type=Resampling.bilinear, save=True, 
                            ow=False, shp=None):
    
    print(f"Loading collection {collection} from CDSE...")

    start = time.time()

    # Reset the process to the CDSE profile immediately before constructing the
    # lazy DEM read. Rasterio obtains AWS credentials through boto3/environment
    # handling, so credential values must not be passed as GDAL options.
    setup_cdse_credentials()

    # out directory
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "DEM.tif")


    # credentials:  S3 Credentials from CDSE 
    # see https://eodata-s3keysmanager.dataspace.copernicus.eu/panel/s3-credentials
    S3_ENDPOINT = "eodata.dataspace.copernicus.eu"

    os.environ["AWS_S3_ENDPOINT"] = S3_ENDPOINT
    os.environ["AWS_HTTPS"] = "YES"
    os.environ["AWS_VIRTUAL_HOSTING"] = "FALSE"
    os.environ["GDAL_HTTP_UNSAFESSL"] = "YES"
    
    # The OpenSearch catalogue currently has no items for this DEM collection.
    # Use the previous catalogue for DEM tiles until they are available there.
    CDSE_URL = (
        "https://stac.dataspace.copernicus.eu/v1/"
        if collection == "cop-dem-glo-30-dged-cog"
        else "https://stac.opensearch.dataspace.copernicus.eu/v1/"
    )
        
    retry = Retry(
        total=5,
        backoff_factor=8,  # waits 0, 16s, 32s, 64s, 128s between retries
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET", "POST"},
        raise_on_status=False,  # prevents urllib3 raising before pystac sees it
        respect_retry_after_header=True,  # Not certain that this header is ever set
        retry_after_max=300,  # cap retry to 5 minutes
    )
    
    cat = pystac_client.Client.open(CDSE_URL, stac_io=StacApiIO(max_retries=retry))
    
    cat.add_conforms_to("ITEM_SEARCH")

    
    # define target information (extent, resolution etc)
    if img4ext:
        print('Reading extent, resolution and epsg from an image..')
        img, info = open_image(img4ext)
        extent_target = info['extent']
        crs = rio.crs.CRS.from_wkt(info['projection'])
        epsg_target = crs.to_epsg()
        resolution = info['geotransform'][1]
    else:
        assert extent_target and resolution and epsg_target, \
            "Please specify the target extent, resolution and EPSG or enter the path to a target image"
            

    # determine AOI bbox in wgs84
    print('Filtering STAC by geometry')
    if shp:
        # Load shapefile
        gdf = gpd.read_file(shp)
        
        # Ensure it's in WGS84 (required by STAC APIs)
        gdf = gdf.to_crs(epsg=4326)
        
        # Merge all geometries into one (important if multiple features)        
        geometry = mapping(gdf.unary_union)
        
    else:


        bbox_of_interest = get_bbox_wgs84(img4ext=img4ext, 
                                          extent_target=extent_target, 
                                          epsg_target=epsg_target, 
                                          buffer_m=1000)
        
        geometry = mapping(box(*bbox_of_interest))
    
    params = {"collections": [collection],
              "intersects": geometry}
    
    items = list(cat.search(**params).items_as_dicts())
    print(f"Number of STAC items returned: {len(items)}")
    if not items:
        raise ValueError(
            f"No items from CDSE collection '{collection}' intersect the target "
            f"area at {CDSE_URL}. Search geometry: {geometry}"
        )

    cdse_session = AWSSession(
        profile_name="cdse",
        region_name="default",
        endpoint_url=S3_ENDPOINT,
        requester_pays=False,
    )

    # Keep creation and computation in the same thread and explicit Rasterio
    # session so GDAL cannot reuse credentials from a preceding USGS read.
    with rio.Env(
        session=cdse_session,
        AWS_VIRTUAL_HOSTING="FALSE",
        AWS_HTTPS="YES",
        GDAL_HTTP_UNSAFESSL="YES",
        GDAL_HTTP_TCP_KEEPALIVE="YES",
    ):
        data = stackstac.stack(
            items=items,
            bounds=extent_target,
            epsg=epsg_target,
            resolution=resolution,
            resampling=reproj_type,
            gdal_env=stackstac.DEFAULT_GDAL_ENV.updated(
                always={
                    "GDAL_NUM_THREADS": -1,
                    "GDAL_HTTP_UNSAFESSL": "YES",
                    "GDAL_HTTP_TCP_KEEPALIVE": "YES",
                    "AWS_VIRTUAL_HOSTING": "FALSE",
                    "AWS_HTTPS": "YES",
                }
            ),
        )

        data = data.mean(dim="time", skipna=True)
        
        if collection == "cop-dem-glo-30-dged-cog":
            data = data.compute(scheduler="single-threaded")
        else:
            load_with_retry(data, max_retries=20, wait_seconds=2)
            
    #  === Extract info_src from xarray ===
    transform = Affine(
        resolution, 0, extent_target[0],
        0, -resolution, extent_target[3]
    )
      

    width = len(data.x)    
    height = len(data.y) 

    dst_crs = CRS.from_epsg(epsg_target)
    

    if save:
        band_data = np.squeeze(data).values.astype("float32")

        # === Save GeoTIFF ===
        profile = {
            'driver': 'GTiff',
            'height': height,
            'width': width,
            'count': 1,
            'dtype': 'float32',
            'crs': dst_crs,
            'transform': transform,
            'nodata': np.nan,
        }
        
        with rio.open(out_path, 'w', **profile) as dst:
            dst.write(band_data, 1)

        print(f"Saved {out_path}")
        
        

        
        
    end = time.time()
    print(f"Total runtime of the program is {end - start} seconds")
    
    return data


def load_latest_cdse_asset(
    collection,
    asset,
    reference_raster_path,
    reproj_type=Resampling.nearest,
):
    """Read and mosaic the newest COG assets from CDSE on a target grid.

    Rasterio's warped virtual dataset is used instead of stackstac here because
    global STAC 1.1 assets can cross projection discontinuities and are not
    reliably windowed by stackstac 0.5.x. Returns the array and source item IDs.
    """
    print(f"Loading latest '{asset}' asset from CDSE collection {collection}...")
    setup_cdse_credentials()

    with rio.open(reference_raster_path) as reference:
        if reference.crs is None:
            raise ValueError(
                f"Reference raster has no CRS: {reference_raster_path}"
            )
        target_crs = reference.crs
        target_transform = reference.transform
        target_width = reference.width
        target_height = reference.height

    bbox_of_interest = get_bbox_wgs84(img4ext=reference_raster_path)
    geometry = mapping(box(*bbox_of_interest))

    retry = Retry(
        total=5,
        backoff_factor=8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET", "POST"},
        raise_on_status=False,
        respect_retry_after_header=True,
        retry_after_max=300,
    )
    cat = pystac_client.Client.open(
        "https://stac.opensearch.dataspace.copernicus.eu/v1/",
        stac_io=StacApiIO(max_retries=retry),
    )
    cat.add_conforms_to("ITEM_SEARCH")
    items = list(
        cat.search(
            collections=[collection],
            intersects=geometry,
            sortby="-datetime",
        ).items_as_dicts()
    )
    if not items:
        raise ValueError(
            f"No items from CDSE collection '{collection}' intersect the target area"
        )

    def item_datetime(item):
        properties = item.get("properties", {})
        return properties.get("datetime") or properties.get("start_datetime") or ""

    latest_datetime = max(item_datetime(item) for item in items)
    latest_items = [
        item for item in items if item_datetime(item) == latest_datetime
    ]

    cdse_session = AWSSession(
        profile_name="cdse",
        region_name="default",
        endpoint_url="eodata.dataspace.copernicus.eu",
        requester_pays=False,
    )
    with rio.Env(
        session=cdse_session,
        AWS_VIRTUAL_HOSTING="FALSE",
        AWS_HTTPS="YES",
        GDAL_HTTP_UNSAFESSL="YES",
        GDAL_HTTP_TCP_KEEPALIVE="YES",
    ):
        data = None
        for item in latest_items:
            try:
                asset_href = item["assets"][asset]["href"]
            except KeyError as error:
                available_assets = sorted(item.get("assets", {}))
                raise ValueError(
                    f"Asset '{asset}' is not present in CDSE item '{item['id']}'. "
                    f"Available assets: {available_assets}"
                ) from error

            with rio.open(asset_href) as source:
                with WarpedVRT(
                    source,
                    crs=target_crs,
                    transform=target_transform,
                    width=target_width,
                    height=target_height,
                    resampling=reproj_type,
                    nodata=source.nodata,
                ) as warped:
                    tile = warped.read(1, masked=True)

            if data is None:
                fill_value = tile.fill_value
                data = np.full(
                    (target_height, target_width),
                    fill_value,
                    dtype=tile.dtype,
                )
            valid = ~np.ma.getmaskarray(tile)
            data[valid] = tile.data[valid]

    if data is None:
        raise ValueError(
            f"No '{asset}' assets could be read from collection '{collection}'"
        )

    item_ids = [item["id"] for item in latest_items]
    print(
        f"Loaded {len(item_ids)} CDSE item(s) for observation {latest_datetime}"
    )
    return data, ",".join(item_ids)
            
    
def convert_sentinel2_bands(outdir,
                            date,
                            resolution=None,
                            img4ext = None,
                            extent_target=None,
                            epsg_target=None,
                            reproj_type=Resampling.bilinear,
                            suffix='',
                            na_value = "NaN",
                            calibration=True,
                            ow=False,
                            max_cc = 90,
                            idList = [],
                            filter_by_geometry = True,
                            save = True, 
                            shp=None,
                            exclude_tiles=None,
                            include_tiles=None,
                            collection = "sentinel-2-l1c",
                            bands=None):
    """
    Loads Sentinel-2 L1C or L2A data from the Copernicus Data Space STAC API,
    reprojects it to a user-defined grid, applies radiometric calibration, and
    optionally saves each band as a GeoTIFF.
    
    The function uses `stackstac` to lazily load Sentinel-2 assets and returns the
    result as an `xarray.DataArray` with 2D solar_zenith and solar_azimuth
    coordinates in degrees (first-valid-item overlap priority), and dimensions:
    
        (time, band, y, x)
    
    
    Parameters
    ----------
        
    outdir : str, optional
        Output directory where GeoTIFF files will be written.
        
    date : str
        Acquisition date in format "YYYY-MM-DD". Only this day will be queried.
    
    resolution : float, optional
        Target pixel size in map units. If None, the native resolution is used.
    
    img4ext : str, optional
        Path to a reference raster used to extract target extent, projection,
        and resolution.
    
    extent_target : list, optional
        Output bounding box [xmin, ymin, xmax, ymax].
    
    epsg_target : int, optional
        Target coordinate reference system EPSG code.
    
    reproj_type : rasterio.enums.Resampling
        Resampling method used during reprojection.
    
    suffix : str
        Optional suffix appended to output filenames; empty by default.
    
    na_value : float or str
        NoData value for output rasters.
    
    calibration : bool
        Apply Sentinel-2 reflectance calibration.
    
    ow : bool
        Overwrite existing files.
    
    max_cc : int
        Maximum allowed cloud cover percentage.
    
    idList : list
        Optional list of Sentinel-2 scene IDs.
    
    filter_by_geometry : bool
        If True, STAC search is constrained to the target geometry.
    
    save : bool
        If True, the output bands are saved as GeoTiff.
    
    Returns
    -------
    xarray.DataArray
        Sentinel-2 data cube with dimensions (time, band, y, x)
        containing calibrated reflectance values.
    """
    
    
    na_value = _numeric_nodata(na_value)
    # out directory
    os.makedirs(outdir, exist_ok=True)

    # logging file
    log_file = os.path.join(outdir, "sentinel2.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.info("Started Sentinel-2 loading from CDSE")


    # credentials:  S3 Credentials from CDSE 
    # see https://eodata-s3keysmanager.dataspace.copernicus.eu/panel/s3-credentials
    S3_ENDPOINT = "eodata.dataspace.copernicus.eu"

    os.environ["AWS_S3_ENDPOINT"] = S3_ENDPOINT
    os.environ["AWS_HTTPS"] = "YES"
    os.environ["AWS_VIRTUAL_HOSTING"] = "FALSE"
    os.environ["GDAL_HTTP_UNSAFESSL"] = "YES"
    

    
    # option 1 - use stackstac
    CDSE_URL = "https://stac.opensearch.dataspace.copernicus.eu/v1/"
    
    retry = Retry(
        total=5,
        backoff_factor=8,  # waits 0, 16s, 32s, 64s, 128s between retries
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET", "POST"},
        raise_on_status=False,  # prevents urllib3 raising before pystac sees it
        respect_retry_after_header=True,  # Not certain that this header is ever set
        # retry_after_max=300,  # cap retry to 5 minutes
    )
    
    cat = pystac_client.Client.open(CDSE_URL, stac_io=StacApiIO(max_retries=retry))


    cat.add_conforms_to("ITEM_SEARCH")
    
    # define target information (extent, resolution etc)
    if img4ext:
        print('Reading extent, resolution and epsg from an image..')
        img, info = open_image(img4ext)
        extent_target = info['extent']
        crs = rio.crs.CRS.from_wkt(info['projection'])
        epsg_target = crs.to_epsg()
        resolution = info['geotransform'][1]
    else:
        assert extent_target and resolution and epsg_target, \
            "Please specify the target extent, resolution and EPSG or enter the path to a target image"
            

    # determine AOI bbox in wgs84
    if filter_by_geometry:
        print('Filtering STAC by geometry')
        # determine AOI bbox in wgs84
        print('Filtering STAC by geometry')
        if shp:
            # Load shapefile
            gdf = gpd.read_file(shp)
            
            # Ensure it's in WGS84 (required by STAC APIs)
            gdf = gdf.to_crs(epsg=4326)
            
            # Merge all geometries into one (important if multiple features)
            # TODO: Check if we can use gdf.union_all() should be used instead of gdf.unary_union
            # geom = gdf.unary_union
            geom = gdf.union_all()
            geom = geom.simplify(0.05, preserve_topology=True)
            geometry = mapping(geom)
            
        else:
      
            bbox_of_interest = get_bbox_wgs84(img4ext=img4ext, 
                                              extent_target=extent_target, 
                                              epsg_target=epsg_target, 
                                              buffer_m=1000)
            
            geometry = mapping(box(*bbox_of_interest))
        
        params = {
            "collections": [collection],
            "intersects": geometry,
            "datetime": f"{date}",
            "query": {
                "eo:cloud_cover": {
                    "lte": max_cc
                    }
                }
            }
        
        
    elif idList:
        print('Filtering STAC by input ID list')
        # Looking for Sentinel-2 L1C
        params = {
            "collections": ["sentinel-2-l1c"],
            "datetime": f"{date}",
            "ids":idList,     
        }

    start = time.time()

    items = search_sentinel2_items(cat, params)
    print(f"Number of STAC items returned: {len(items)}")
    
    
    if exclude_tiles:
        excluded_tiles = {
            str(tile).strip().upper().removeprefix("MGRS-")
            for tile in exclude_tiles
        }
        filtered_items = [
            item for item in items
            if (
                str(item.get("properties", {}).get("grid:code", ""))
                .upper().removeprefix("MGRS-")
                not in excluded_tiles
                and (
                    len(str(item.get("id", "")).split("_")) < 6
                    or str(item["id"]).split("_")[5].upper()
                    not in excluded_tiles
                )
            )
        ]
        print(
            f"Excluded {len(items) - len(filtered_items)} Sentinel-2 STAC item(s) "
            f"for tile(s): {', '.join(sorted(excluded_tiles))}"
        )
        items = filtered_items
        print(f"Number of items after exclusion: {len(items)}")

    if include_tiles:
        included_tiles = {
            str(tile).strip().upper().removeprefix("MGRS-")
            for tile in include_tiles
        }
        filtered_items = [
            item for item in items
            if (
                str(item.get("properties", {}).get("grid:code", ""))
                .upper().removeprefix("MGRS-") in included_tiles
                or (
                    len(str(item.get("id", "")).split("_")) >= 6
                    and str(item["id"]).split("_")[5].upper() in included_tiles
                )
            )
        ]
        print(
            f"Filtering Sentinel-2 STAC items for tile(s): "
            f"{', '.join(sorted(included_tiles))}"
        )
        print(
            f"Kept {len(filtered_items)} of {len(items)} Sentinel-2 STAC item(s)"
        )
        items = filtered_items


    if len(items) == 0:

        return None, None
    

    
    if bands is None and collection == "sentinel-2-l1c":
        bands = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B11', 'B12', 'B8A']
    elif bands is None and collection == "sentinel-2-l2a":
        bands = ['B02_20m', 'B03_20m', 'B04_20m', 'B05_20m', 'B06_20m', 'B07_20m', 'B08_10m', 'B11_20m', 'B12_20m', 'B8A_20m']
    

    # id of the scene 
    image_id = items[0]['id']
    
    print(f"Loading {image_id}")

    # Split by underscore
    parts = image_id.split("_")
    
    # Replace the tile (3rd element, index 2) with "merged"
    parts[5] = "merged"
    
    match = re.search(r'_N(\d{4})_', image_id)
    baseline = int(match.group(1)) if match else None
    
    # Reconstruct the new ID
    merged_image_id = "_".join(parts)
    
    logging.info(f"Processing {image_id}")                
    print("Processing %s " %image_id)
    
        
    # create folder
    if save:
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(os.path.join(outdir, f"{merged_image_id}"), exist_ok=True)

    try:
    
        data = stackstac.stack(
            items=items,
            bounds=extent_target,
            epsg=epsg_target,
            resolution=resolution,
            assets=bands,
            resampling=reproj_type,
            fill_value=na_value,
            xy_coords="center",
            gdal_env=stackstac.DEFAULT_GDAL_ENV.updated(
                 {
                     "GDAL_NUM_THREADS": -1,
                     "GDAL_HTTP_UNSAFESSL": "YES",
                     "GDAL_HTTP_TCP_KEEPALIVE": "YES",
                     "AWS_VIRTUAL_HOSTING": "FALSE",
                     "AWS_HTTPS": "YES"
                 }
                 ),
             )
    
        # Replace 0 with NaN
        data = data.where((data != 0) & (data != na_value), np.nan)
        data.attrs["no_data_value"] = na_value
        
        # Group by day and compute mean
        data = data.groupby("time.day").max(dim="time", skipna=True)
        if collection == "sentinel-2-l2a":
            # Keep STAC asset names for loading, then expose the band names
            # expected by training, classification, and prepared-band caches.
            data = data.assign_coords(band=[
                str(band).removesuffix("_20m").removesuffix("_10m")
                for band in data.band.values
            ])
        

    except Exception as e:
        msg = f"Failed to load data for {merged_image_id}: {str(e)}"
        logging.error(msg)
        print(msg)
        return    
    
    #=== Extract info_src from xarray ===
    transform = data.attrs['transform']
  
    width = len(data.x)    
    height = len(data.y) 

    dst_crs = CRS.from_epsg(epsg_target)
    
    
    if calibration:
        offset = -1000
        if baseline >= 400:
            data = (data + offset) * 0.0001
        else:
            raise ValueError("Old Sentinel-2 processing baseline (<0400) not supported")
            
    data = data.where(data > 0)

    # Materialize the complete DataArray once, using the same retry logic as
    # the development workflow. This prevents one remote read/reprojection
    # per band and makes transient CDSE failures recoverable.
    load_with_retry(data, max_retries=20, wait_seconds=2)

    zenith, azimuth = load_s2_solar_angle_grids(
        items,
        dst_crs=epsg_target,
        dst_transform=transform,
        dst_shape=(height, width),
    )
    data = attach_solar_angles(data, zenith, azimuth)

    # Iterate through bands
    if save:
        print("STAC DataArray loaded; saving bands from memory")
        save_stac_bands(
            data,
            outdir,
            merged_image_id,
            transform,
            dst_crs,
            ow=ow,
            suffix=suffix,
        )
        save_solar_angles(data, outdir, merged_image_id, transform, dst_crs, ow=ow)

        
        
    end = time.time()
    print(f"Total runtime of the program is {end - start} seconds")
    
    return data, merged_image_id


    

        
    

if __name__ == "__main__":    

    setup_cdse_credentials()
    resolution = 10
    epsg_target = 32719

    extent_target = [354000, 6014000, 362000, 6022000]

    date = "2015-08-18"

    outdir = r'/mnt/CEPH_PROJECTS/SNOWCOP/Vale/test/stac_test'

    start = time.time()


    data, scene_id = convert_sentinel2_bands(outdir, date, resolution=resolution, img4ext=None, 
                            epsg_target=epsg_target, extent_target=extent_target, reproj_type=Resampling.cubic, 
                            suffix='', na_value = "NaN", calibration=True,
                            ow=False, save=False, collection = "sentinel-2-l2a")

    # data = data.load()
    end = time.time()
    print(f"Total runtime of the program is {end - start} seconds")




# ds_odata = xr.open_dataset(r'/mnt/CEPH_PROJECTS/SNOWCOP/Vale/test/stac_test/tile/T19HCC/S2C_MSIL1C_20250206T143811_N0511_R096_T19HCC_20250206T161931/T19HCC_20250206T143811_B01_tmp.tif')


    
# opzione per salvare output oppure leggo array

# processare ghiacciai?
# check openeo
