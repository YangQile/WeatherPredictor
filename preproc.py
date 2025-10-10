import xarray as xr
import numpy as np
import os
import json
from tqdm import tqdm
import zarr
from numcodecs import Blosc

class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def main(params):
    """
    Processes a single large ERA5 NetCDF file into train/val/test sets
    in Zarr format, and saves necessary metadata.
    """
    # --- 1. Load ERA5 Dataset ---
    print("Step 1: Loading ERA5 dataset...")
    if not os.path.exists(params['era5_data_path']):
        raise FileNotFoundError(f"ERA5 data file not found at: {params['era5_data_path']}")
    
    # Use xarray to open the dataset. `chunks` helps manage memory for large files.
    ds = xr.open_dataset(params['era5_data_path'], chunks={'time': 100})
    print("Dataset loaded successfully.")
    print(ds)

    # --- 2. Extract and Save Grid Metadata ---
    # With ERA5, we have one single, unified grid.
    print("\nStep 2: Extracting and saving grid metadata...")
    
    # Get coordinate values from the dataset
    lat_vals = ds.latitude.values
    lon_vals = ds.longitude.values

    grid_metadata = {
        'lat_min': float(np.min(lat_vals)),
        'lon_min': float(np.min(lon_vals)),
        'resolution_lat': float(abs(lat_vals[1] - lat_vals[0])),
        'resolution_lon': float(abs(lon_vals[1] - lon_vals[0])),
        'grid_height': len(lat_vals),
        'grid_width': len(lon_vals)
    }

    output_dir = params['processed_data_dir']
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, "grid_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(grid_metadata, f, indent=4)
    print(f"Unified grid metadata saved to {metadata_path}")

    # --- 3. Process Target Variable (Precipitation) ---
    print("\nStep 3: Processing target variable (precipitation)...")
    target_var = params['target_variable']
    
    # ERA5's total precipitation ('tp') is cumulative. We need the hourly rate.
    # We calculate the difference between consecutive time steps.
    precip_rate = ds[target_var].diff(dim='time', label='lower')
    # The first time step will be NaN after diff(), so we fill it with 0.
    precip_rate = precip_rate.fillna(0)
    # Ensure precipitation is non-negative.
    precip_rate = precip_rate.where(precip_rate >= 0, 0)
    
    # Add this processed variable back to the dataset for easy access
    ds['precip_rate'] = precip_rate
    print("Precipitation converted from cumulative to rate.")

    # --- 4. Split Data into Train/Val/Test by Time ---
    print("\nStep 4: Splitting data into train, validation, and test sets...")
    ds = ds.rename({'valid_time':'time'})
    total_time = len(ds.time)
    train_end_idx = int(total_time * 0.8)
    val_end_idx = int(total_time * 0.9)

    ds_train = ds.isel(time=slice(0, train_end_idx))
    ds_val = ds.isel(time=slice(train_end_idx, val_end_idx))
    ds_test = ds.isel(time=slice(val_end_idx, None))

    print(f"Data split: {len(ds_train.time)} train, {len(ds_val.time)} val, {len(ds_test.time)} test steps.")

    # --- 5. Calculate and Save Normalization Stats from Training Set ---
    print("\nStep 5: Calculating and saving normalization statistics from training set...")
    norm_stats = {}
    
    # For input features
    for var in tqdm(params['era5_variables'], desc="Calculating stats for input vars"):
        mean = float(ds_train[var].mean())
        std = float(ds_train[var].std())
        norm_stats[var] = {'mean': mean, 'std': std}

    # For the target variable (we normalize the log-transformed version)
    precip_log_train = np.log1p(ds_train['precip_rate'])
    norm_stats['precip_rate_log'] = {
        'mean': float(precip_log_train.mean()),
        'std': float(precip_log_train.std())
    }
    
    stats_path = os.path.join(output_dir, "normalization_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(norm_stats, f, indent=4, cls=NumpyEncoder)
    print(f"Normalization stats saved to {stats_path}")

    # --- 6. Apply Normalization and Save Final Zarr Files ---
    print("\nStep 6: Applying normalization and saving final Zarr datasets...")
    
    all_vars = params['era5_variables'] + ['precip_rate']
    
    for name, dset in [("train", ds_train), ("val", ds_val), ("test", ds_test)]:
        print(f"Processing and saving '{name}.zarr'...")
        # Create an empty dataset to store normalized data
        ds_normalized = xr.Dataset()
        
        # Normalize input variables
        for var in params['era5_variables']:
            mean = norm_stats[var]['mean']
            std = norm_stats[var]['std']
            ds_normalized[var] = (dset[var] - mean) / (std + 1e-6)
            
        # Log-transform and normalize target variable
        precip_log = np.log1p(dset['precip_rate'])
        mean = norm_stats['precip_rate_log']['mean']
        std = norm_stats['precip_rate_log']['std']
        ds_normalized['precip_rate_log'] = (precip_log - mean) / (std + 1e-6)
        
        # Add coordinates (lat/lon are not normalized)
        ds_normalized['latitude'] = dset.latitude
        ds_normalized['longitude'] = dset.longitude
        
        # Save to Zarr
        zarr_path = os.path.join(output_dir, name)
        # Using encoding to specify compressor for better performance
        # encoding = {var: {'compressors': [Blosc(cname='zstd', clevel=3, shuffle=2)]} for var in ds_normalized.data_vars}
        ds_normalized.to_zarr(zarr_path, mode='w')
    
    print("\nPreprocessing with ERA5 data complete!")


if __name__ == '__main__':
    PARAMS_PATH = "params.json"
    try:
        with open(PARAMS_PATH) as f:
            params = json.load(f)
    except Exception as e:
        print(f"Error loading '{PARAMS_PATH}': {e}")
        exit()
    
    main(params)