import os
import json
import random
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import rasterio
import re
import numpy as np
import multiprocessing

# Define the root directories for tier 1 and tier 3
DATA_DIRS = {
    "tier3": r"C:\Users\suhas\Downloads\geotiffs\tier3",
    "tier1": r"C:\Users\suhas\Downloads\geotiffs\tier1",
}

OUTPUT_DIR = "building_image_pairs_8000_simplified_mp"
TARGET_SAMPLES_PER_CLASS = 8000
DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

# Create the output directory structure (do this outside the if block as it's only done once)
os.makedirs(OUTPUT_DIR, exist_ok=True)
for damage_class in DAMAGE_CLASSES:
    os.makedirs(os.path.join(OUTPUT_DIR, damage_class), exist_ok=True)

def geocoords_to_pixel_rasterio(dataset, longitude, latitude):
    """Converts geographic coordinates to pixel coordinates using rasterio."""
    try:
        transform = dataset.transform
        col, row = ~transform * (longitude, latitude)
        return int(col), int(row)
    except Exception as e:
        print(f"Error in geocoords_to_pixel_rasterio: {e}")
        return None, None

def process_building(building_info, output_root_dir):
    """Processes a single building to extract and save image pair."""
    pre_image_path = building_info['pre_image_path']
    post_image_path = building_info['post_image_path']
    min_x_pixel = building_info['min_x_pixel']
    min_y_pixel = building_info['min_y_pixel']
    max_x_pixel = building_info['max_x_pixel']
    max_y_pixel = building_info['max_y_pixel']
    damage_label = building_info['damage_label']
    output_subdir = os.path.join(output_root_dir, damage_label)
    filename = building_info['filename']
    pre_width = building_info['pre_image_width']
    pre_height = building_info['pre_image_height']
    post_width = building_info['post_image_width']
    post_height = building_info['post_image_height']

    try:
        # Clamp coordinates for pre-disaster image
        pre_min_x = max(0, min(min_x_pixel, pre_width - 1))
        pre_max_x = max(0, min(max_x_pixel, pre_width - 1))
        pre_min_y = max(0, min(min_y_pixel, pre_height - 1))
        pre_max_y = max(0, min(max_y_pixel, pre_height - 1))

        # Clamp coordinates for post-disaster image
        post_min_x = max(0, min(min_x_pixel, post_width - 1))
        post_max_x = max(0, min(max_x_pixel, post_width - 1))
        post_min_y = max(0, min(min_y_pixel, post_height - 1))
        post_max_y = max(0, min(max_y_pixel, post_height - 1))

        if pre_min_x < pre_max_x and pre_min_y < pre_max_y and post_min_x < post_max_x and post_min_y < post_max_y:
            try:
                with rasterio.open(pre_image_path) as pre_src, rasterio.open(post_image_path) as post_src:
                    pre_img_array = pre_src.read(window=rasterio.windows.Window(pre_min_x, pre_min_y, pre_max_x - pre_min_x, pre_max_y - pre_min_y)).astype(np.float32)
                    post_img_array = post_src.read(window=rasterio.windows.Window(post_min_x, post_min_y, post_max_x - post_min_x, post_max_y - post_min_y)).astype(np.float32)

                    def save_image(img_array, filepath):
                        if img_array.size > 0:
                            img_array = (img_array - np.min(img_array)) / (np.max(img_array) - np.min(img_array) + 1e-8) * 255
                            img_array = img_array.astype(np.uint8)
                            if img_array.shape[0] == 1:
                                Image.fromarray(img_array[0], mode='L').save(filepath)
                            elif img_array.shape[0] == 3:
                                Image.fromarray(img_array.transpose(1, 2, 0)).save(filepath)

                    save_image(pre_img_array, os.path.join(output_subdir, f"pre_disaster_{filename}.png"))
                    save_image(post_img_array, os.path.join(output_subdir, f"post_disaster_{filename}.png"))
                    return (damage_label, True)
            except rasterio.RasterioIOError as e:
                return (damage_label, f"Error opening image(s) {pre_image_path}, {post_image_path}: {e}")
            except Exception as e:
                return (damage_label, f"Error processing image pair {pre_image_path}, {post_image_path}: {e}")
        else:
            return (damage_label, f"Warning: Invalid bounding box after clamping for pair ({pre_image_path}, {post_image_path}), bbox: ({min_x_pixel}, {min_y_pixel}, {max_x_pixel}, {max_y_pixel})")
    except Exception as e:
        return (damage_label, f"Error in process_building: {e}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    multiprocessing.set_start_method('spawn')

    extracted_counts = multiprocessing.Manager().dict({cls: 0 for cls in DAMAGE_CLASSES})
    lock = multiprocessing.Lock()
    all_building_data = defaultdict(list)

    # Collect building data
    for folder_name, folder_path in DATA_DIRS.items():
        labels_path = os.path.join(folder_path, "labels")
        images_path = os.path.join(folder_path, "images")

        if not os.path.exists(labels_path) or not os.path.exists(images_path):
            print(f"Warning: Labels or images folder not found in {folder_path}")
            continue

        print(f"Collecting building data from folder: {folder_name}")
        for file in tqdm(os.listdir(labels_path)):
            if file.endswith("_post_disaster.json"):
                label_file_path = os.path.join(labels_path, file)
                base_filename = file.replace("_post_disaster.json", "")
                post_image_file_path = os.path.join(images_path, f"{base_filename}_post_disaster.tif")
                pre_image_file_path = os.path.join(images_path, f"{base_filename}_pre_disaster.tif")

                if not os.path.exists(post_image_file_path) or not os.path.exists(pre_image_file_path):
                    continue

                try:
                    with open(label_file_path, 'r') as f:
                        data = json.load(f)
                        for i, feature in enumerate(data['features']['lng_lat']):
                            if feature['properties'].get('feature_type') == 'building':
                                damage = feature['properties'].get('subtype')
                                if damage in DAMAGE_CLASSES:
                                    wkt_string = feature['wkt']
                                    coordinates_str = re.findall(r"(-?\d+\.\d+ -?\d+\.\d+)", wkt_string)
                                    if coordinates_str:
                                        lon_lats = [list(map(float, coord.split())) for coord in coordinates_str]
                                        lons = [coord[0] for coord in lon_lats]
                                        lats = [coord[1] for coord in lon_lats]

                                        min_lon = min(lons)
                                        max_lon = max(lons)
                                        min_lat = min(lats)
                                        max_lat = max(lats)

                                        try:
                                            with rasterio.open(post_image_file_path) as post_src, rasterio.open(pre_image_file_path) as pre_src:
                                                min_x_pixel_raw, max_y_pixel_raw = geocoords_to_pixel_rasterio(post_src, min_lon, max_lat)
                                                max_x_pixel_raw, min_y_pixel_raw = geocoords_to_pixel_rasterio(post_src, max_lon, min_lat)

                                                if all(val is not None for val in [min_x_pixel_raw, max_y_pixel_raw, max_x_pixel_raw, min_y_pixel_raw]):
                                                    min_x_pixel = min(min_x_pixel_raw, max_x_pixel_raw)
                                                    max_x_pixel = max(max_x_pixel_raw, min_x_pixel_raw)
                                                    min_y_pixel = min(min_y_pixel_raw, max_y_pixel_raw)
                                                    max_y_pixel = max(max_y_pixel_raw, min_y_pixel_raw)

                                                    all_building_data[damage].append({
                                                        'pre_image_path': pre_image_file_path,
                                                        'post_image_path': post_image_file_path,
                                                        'min_x_pixel': min_x_pixel,
                                                        'min_y_pixel': min_y_pixel,
                                                        'max_x_pixel': max_x_pixel,
                                                        'max_y_pixel': max_y_pixel,
                                                        'damage_label': damage,
                                                        'filename': f"{base_filename}_{i}",
                                                        'pre_image_width': pre_src.width,
                                                        'pre_image_height': pre_src.height,
                                                        'post_image_width': post_src.width,
                                                        'post_image_height': post_src.height
                                                    })
                                                else:
                                                    print(f"Warning: Could not convert coordinates to pixels for {post_image_file_path}, feature {feature}")
                                        except rasterio.RasterioIOError as e:
                                            print(f"Could not open image(s) for coordinate conversion: {e}")
                                        except Exception as e:
                                            print(f"Error processing coordinates: {e}")
                                    else:
                                        print(f"Warning: Could not parse coordinates from WKT for {label_file_path}, feature {feature}")
                except Exception as e:
                    print(f"Error reading or processing {label_file_path}: {e}")

    # Distribute tasks to worker processes
    num_processes = multiprocessing.cpu_count()  # Use all available CPU cores
    pool = multiprocessing.Pool(processes=num_processes)

    print(f"\nUsing {num_processes} processes for extraction.")
    tasks = []
    for damage_class in DAMAGE_CLASSES:
        random.shuffle(all_building_data[damage_class])
        samples_to_process = min(TARGET_SAMPLES_PER_CLASS, len(all_building_data[damage_class]))
        print(f"Queueing {samples_to_process} building(s) for class: {damage_class}")
        for i in range(samples_to_process):
            all_building_data[damage_class][i]['filename'] = f"{i:08d}" # Simplified filename with sequential index
            tasks.append(all_building_data[damage_class][i])

    # Apply the process_building function to each task in parallel
    for result in tqdm(pool.imap_unordered(process_building, [(task, OUTPUT_DIR) for task in tasks]), total=len(tasks)):
        damage_label, message = result
        with lock:
            if extracted_counts[damage_label] < TARGET_SAMPLES_PER_CLASS:
                if message is True:
                    extracted_counts[damage_label] += 1
                elif isinstance(message, str) and "Warning" not in message:
                    print(f"Process: {message}")

    pool.close()
    pool.join()

    print("\nExtraction of pre and post disaster image pairs complete!")
    print(f"Building image pairs saved in: {OUTPUT_DIR}")
    for damage_class in DAMAGE_CLASSES:
        print(f"Number of '{damage_class}' image pairs extracted: {extracted_counts[damage_class]}")