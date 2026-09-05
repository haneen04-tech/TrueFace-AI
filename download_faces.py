from bing_image_downloader import downloader
import os

print("Downloading diverse 'Real' faces (Celebrities, Group Photos, Studio Lighting)...")

# These searches will add the diversity your model was missing
queries = [
    "indian actor movie still portrait",
    "group of friends taking a selfie",
    "professional corporate headshot lighting"
]

for query in queries:
    downloader.download(query, limit=10, output_dir='dataset_addition', 
                        adult_filter_off=False, force_replace=False, timeout=60)
    
print("\n--- DONE ---")
print("Look for the new 'dataset_addition' folder.")
print("Pick the best images and move them into your 'dataset/real/' folder before training again!")