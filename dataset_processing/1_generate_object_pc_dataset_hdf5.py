# Point Cloud Processing Script 

# Purpose:
# This script processes raw point cloud files (PCD format) into fixed-size samples stored in an HDF5 file. It segments large point clouds into smaller chunks while preserving spatial relationships and handles padding for incomplete samples. 

# How It Works: 

#      Input Handling: Takes a directory path containing PCD files
#      Point Cloud Processing:
#          Reads each PCD file using Open3D
#          Extracts point coordinates (XYZ) and colors (RGB)
#          Segments each point cloud into chunks of specified size
#          Pads the last chunk with zeros if it has fewer points than desired
         
#      Sample Generation:
#          Creates a specified number of samples
#          If insufficient point clouds exist, pads with zero samples
#          Maintains spatial order by taking contiguous point segments
         
#      Output:
#          Saves processed data in HDF5 format with two datasets:
#              point_clouds: 3D coordinates (N×P×3)
#              color_clouds: RGB colors (N×P×3)
             
#          Names output file using object name, sample count, points per sample, and EAN code
         
     

# Key Parameters: 

#      object_pointcloud_files_path: Directory containing PCD files
#      desired_number_of_points_per_sample: Points per chunk (e.g., 1024)
#      desired_number_of_object_samples: Total samples to generate
#      output_folder: Destination directory for HDF5 file
     

# Usage Example: 
# python 1_generate_object_pc_dataset_hdf5.py \
#   /path/to/pcd_files \
#   1024 \
#   100 \
#   /output/directory \

# For a complete set of object samples to use to generate a segmentation sample run each of the following 

# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/biscuit_spread_lotus_400gm_5410126116953/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/honey_rowse_340gm_5011273047215/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hot_choc_cadbury_bournville_cocoa_ideal_for_baking_250gm_5034660021445/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/jam_hartleys_strawberry_300gm_5060391624518/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/ketchup_heinz_400ml_8715700124728/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/pasta_napolina_rigatoni_no_38_500gm_5000232024725/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/pasta_napolina_penne_no_50_500gm_5000232024442/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/shampoo_head_and_shoulders_classic_225ml_4084500015012/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/soap_bar_dove_original_beauty_cream_bar_6x_90gm_8720181218293/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/tomato_sauce_dolmio_7_vegetables_tomato_and_chilli_pasta_sauce_350gm_4002359015373/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/

# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/jam_hartleys_apricot_300gm_5060391624495/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hot_choc_cadbury_250gm_5034660021537/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hazelnut_cocoa_spread_nutella_200gm_80135463/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/crunchy_peanut_butter_sunpat_400gm_5060391623092/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/coffee_instant_kenco_millicano_americano_100gm_8711000519141/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/cereal_kelloggs_crunchy_nut_honey_and_nut_300gm_5053827209762/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/biscuits_belvita_breakfast_biscuits_golden_oats_5_pack_225gm_7622210740458/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/cereal_nesquick_chocolate_and_banana_pillows_350gm_7613287087713/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/coffee_nescafe_3in1_original_6cups_7613038575650/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
# python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/condiments_salt_saxa_fine_sea_salt_350gm_5019989103096/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/


# Output File Naming:
# [object_name]_[num_samples]_[points_per_sample].h5




# # List of objects in the point cloud dataset
# #1 COFFEE
# EAN_code= "8711000519325"
# object_name= "coffee_kenco_100gm"

# EAN_code= "7613038575650"
# object_name= "coffee_nescafe_3in1_original_6cups"

# EAN_code= "5039303005004"
# object_name= "coffee_instant_costa_coffee_smooth_medium_roast_100gm"

# EAN_code= "8711000519141"
# object_name= "coffee_instant_kenco_millicano_americano_100gm"

# EAN_code= "8445290044785"
# object_name= "coffee_nescafe_gold_blend_roastery_collection_95gm"


# #2 Liquid Handwash
# EAN_code= "8714789673653"
# object_name= "liquid_handwash_palmolive_hygiene_plus_sensitive_300ml"

# EAN_code= "8003520013026"
# object_name= "liquid_handwash_palmolive_milk_and_honey_300ml"

# EAN_code= "8003520023322"
# object_name= "liquid_handwash_palmolive_antibacterial_300ml"

# EAN_code= "5000101346170"
# object_name= "liquid_handwash_carex_original_250ml"

# EAN_code= "5000101959509"
# object_name= "liquid_handwash_carex_moisture_plus_250ml"

# EAN_code= "4000388177000"
# object_name= "liquid_handwash_dove_moisturising_250ml"

# EAN_code= "8720181049361"
# object_name= "liquid_handwash_dove_care_and_protect_250ml"


# #3 HOT CHOCOLATE
# EAN_code= ""
# EAN_product_name= "hot_choc_cadbury_250gm"

# EAN_code= ""
# EAN_product_name= "hot_choc_instant_cadbury_400gm"

# EAN_code= "5034660021445"
# object_name= "hot_choc_cadbury_bournville_cocoa_ideal_for_baking_250gm"

# EAN_code= ""
# EAN_product_name= "hot_choc_instant_galaxy_370gm"


# #4 HONEY
# EAN_code= "5011273047215"
# EAN_product_name= "honey_rowse_340gm"


# #5 JAM
# EAN_code= "5060391624495"
# object_name= "jam_hartleys_apricot_300gm"

# EAN_code= "5060391624518"
# object_name= "jam_hartleys_strawberry_300gm"

# EAN_code= "5060391625119"
# object_name= "jam_hartleys_pineapple_300gm"

# EAN_code= "3045320094084"
# object_name= "jam_bonne_maman_raspberry_conserve_370gm"

# EAN_code= "3045320094053"
# object_name= "jam_bonne_maman_bitter_orange_fine_marmalade_370gm"


# #6 CEREALS
# EAN_code= "5053827209762"
# object_name= "cereal_kelloggs_crunchy_nut_honey_and_nut_300gm"

# EAN_code= "7613287087713"
# object_name= "cereal_nesquick_chocolate_and_banana_pillows_350gm"

# EAN_code= "5000108031192"
# object_name= "cereal_quaker_oat_so_simple_simply_strawberry_porridge_8_sachets_260gm"

# EAN_code= "5000108030553"
# object_name= "cereal_quaker_oat_so_simple_golden_syrup_porridge_10_sachets_360gm"


# #7 MICROWAVE RICE
# EAN_code= "5010034012110"
# object_name= "microwave_rice_bens_original_cajun_spiced_250gm"

# EAN_code= "5010034013681"
# object_name= "microwave_rice_bens_original_basmati_classic_220gm"

# EAN_code= "5010034013674"
# object_name= "microwave_rice_bens_original_long_grain_classic_220gm"

# EAN_code= "5011157888101"
# object_name= "microwave_rice_tilda_steamed_pure_basmati_rice_250gm"

# EAN_code= "5011157888132"
# object_name= "microwave_rice_tilda_steamed_wholegrain_basmati_rice_250gm"


# #8 SOAP BAR
# EAN_code= "8720181218224"
# object_name= "soap_bar_dove_original_beauty_cream_bar_1x_90gm"

# EAN_code= "8720181218279"
# object_name= "soap_bar_dove_original_beauty_cream_bar_2x_90gm"

# EAN_code= "8720181218286"
# object_name= "soap_bar_dove_original_beauty_cream_bar_4x_90gm"

# EAN_code= "8720181218293"
# object_name= "soap_bar_dove_original_beauty_cream_bar_6x_90gm"

# EAN_code= "8901030024061"
# object_name= "soap_bar_pears_transparent_soap_lemon_flower_extracts_125gm"

# EAN_code= "5000101082566"
# object_name= "soap_bar_imperial_leather_original_4x_100gm"

# EAN_code= "5000101082214"
# object_name= "soap_bar_imperial_leather_gentle_care_4x_100gm"

# EAN_code= "5025404001274"
# object_name= "soap_bar_sheild_fresh_aqua_deodorising_4x_115gm"


# #9 CONDIMENTS
# EAN_code= "5019989103096"
# object_name= "condiments_salt_saxa_fine_sea_salt_350gm"

# EAN_code= "5010024111069"
# object_name= "condiments_salt_saxa_fine_salt_750gm"


# #10 TINNED SOUP
# EAN_code= "5000157146816"
# object_name= "tinned_soup_heinz_creamy_tomato_soup_plant_based_400gm"


# #11 TOMATO SAUCE
# EAN_code= "4002359015373"
# object_name= "tomato_sauce_dolmio_7_vegetables_tomato_and_chilli_pasta_sauce_350gm"

# EAN_code= "4002359004841"
# object_name= "tomato_sauce_dolmio_bolognese_smooth_tomato_pasta_sauce_750gm"

# EAN_code= "4002359014673"
# object_name= "tomato_sauce_bens_original_chilli_con_carne_medium_450gm"

# EAN_code= "5000157146298"
# object_name= "tomato_sauce_heinz_sun_dried_cherry_tomato_and_basil_350gm"


# #12 SHOWER GEL
# EAN_code= "5000101500183"
# object_name= "shower_gel_original_source_rhubarb_and_raspberry_250ml"

# EAN_code= "5000101100468"
# object_name= "shower_gel_original_source_coconut_and_shea_butter_250ml"

# EAN_code= "5000101845208"
# object_name= "shower_gel_original_source_mint_and_tea_tree_250ml"


# #13 SHOWER CREAM
# EAN_code= "8714789732923"
# object_name= "shower_cream_palmolive_naturals_coconut_and_milk_250ml"

# EAN_code= "8714789732879"
# object_name= "shower_cream_palmolive_naturals_milk_and_honey_250ml"


# #14 MOISTURISING CREAM
# EAN_code= "4005808890576"
# object_name= "moisturising_cream_nivea_soft_with_jojoba_oil_250ml"


# #15 HAIR AND BODY WASH
# EAN_code= "5029066007155"
# object_name= "hair_and_body_wash_childs_farm_organic_sweet_orange_250ml"


# #16 CONDITIONER
# EAN_code= "3600524074807"
# object_name= "conditioner_loreal_paris_elvive_bond_repair_conditioner_150ml"


# #17 PASTA
# EAN_code= "5000232024442"
# object_name= "pasta_napolina_penne_no_50_500gm"

# EAN_code= "5000232027306"
# object_name= "pasta_napolina_lasagna_sheets_375gm"

# EAN_code= "5000232024428"
# object_name= "pasta_napolina_fusilli_no_56_500gm"

# EAN_code= "5000232024725"
# object_name= "pasta_napolina_rigatoni_no_38_500gm"


# #18 BISCUITS
# EAN_code= "7622210740458"
# object_name= "biscuits_belvita_breakfast_biscuits_golden_oats_5_pack_225gm"


# #19 TEA
# EAN_code= "5000208046607"
# object_name= "tea_tetley_discovery_black_tea_with_lemon_and_ginger_20_bags_46gm"

# EAN_code= "070177264574"
# object_name= "tea_twinings_lemon_green_tea_20_bags_40gm"

# EAN_code= "5010357112009"
# object_name= "tea_taylors_of_harrogate_yorkshire_tea_40_bags_125gm"


# #20 NAIL POLISH REMOVER
# EAN_code= "309971370281"
# object_name= "nail_polish_remover_cutex_ultra_powerful_200ml"

# EAN_code= "309971370212"
# object_name= "nail_polish_remover_cutex_nourishing_100ml"

# EAN_code= "309971370274"
# object_name= "nail_polish_remover_cutex_ultra_powerful_100ml"


# #21 DISH WASH LIQUID
# EAN_code= "8006540723432"
# object_name= "dishwash_fairy_original_383ml"

# EAN_code= "8006540994474"
# object_name= "dishwash_fairy_lemon_320ml"


# #22 KETCHUP
# EAN_code= "8715700124728"
# object_name= "ketchup_heinz_400ml"


# #23 SPREADS
# EAN_code= "5410126116953"
# object_name= "biscuit_spread_lotus_400gm"

# EAN_code= ""
# object_name= "hazelnut_cocoa_spread_nutella_350gm"

# EAN_code= "80135463"
# object_name= "hazelnut_cocoa_spread_nutella_200gm"

# EAN_code= "5060391623092"
# object_name= "crunchy_peanut_butter_sunpat_400gm"


# #24 SHAMPOO
# EAN_code= "8006540810538"
# object_name= "shampoo_head_and_shoulders_classic_400ml"

# EAN_code= "4084500015012"
# object_name= "shampoo_head_and_shoulders_classic_225ml"

# EAN_code= "5410076229468"
# object_name= "shampoo_head_and_shoulders_citrus_250ml"

# EAN_code= "8006540810729"
# object_name= "shampoo_head_and_shoulders_citrus_400ml"

# EAN_code= "3600523586417"
# object_name= "shampoo_loreal_paris_elvive_dream_lengths_long__damaged_hair_500ml"


# #25 TOOTH PASTE
# EAN_code= "8718951099135"
# object_name= "tooth_paste_colgate_max_white_optic_75ml"

# EAN_code= "8718951166127"
# object_name= "tooth_paste_colgate_max_fresh_cooling_crystals_75ml"

# EAN_code= "8714789710624"
# object_name= "tooth_paste_colgate_total_active_fresh_125ml"

# EAN_code= "5054563087195"
# object_name= "tooth_paste_aquafresh_kids_splash_strawberry_3_to_8_years_75ml"

# EAN_code= "8001090291035"
# object_name= "tooth_paste_oral_B_3D_white_arctic_fresh_75ml"



import os
import sys
import argparse
import numpy as np
import open3d as o3d
import h5py

def process_point_clouds(input_dir, points_per_sample, num_samples, output_dir):
    # Get all PCD files in the input directory
    pcd_files = [f for f in os.listdir(input_dir) if f.endswith('.pcd')]
    if not pcd_files:
        print(f"Error: No PCD files found in directory {input_dir}")
        return
    
    # Initialize storage for all samples
    point_clouds = []
    color_clouds = []
    
    # Process each PCD file
    for pcd_file in pcd_files:
        file_path = os.path.join(input_dir, pcd_file)
        cloud = o3d.io.read_point_cloud(file_path)
        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors)
        
        if len(points) == 0:
            print(f"Warning: Empty point cloud in {pcd_file}, skipping.")
            continue
            
        # Calculate number of full samples we can get from this point cloud
        num_full_samples = len(points) // points_per_sample
        remaining_points = len(points) % points_per_sample
        
        # Process full samples
        for i in range(num_full_samples):
            start_idx = i * points_per_sample
            end_idx = start_idx + points_per_sample
            point_clouds.append(points[start_idx:end_idx])
            color_clouds.append(colors[start_idx:end_idx])
            
            if len(point_clouds) >= num_samples:
                break
        
        # Process remaining points (last partial sample)
        if remaining_points > 0 and len(point_clouds) < num_samples:
            start_idx = num_full_samples * points_per_sample
            point_sample = points[start_idx:]
            color_sample = colors[start_idx:]
            
            # Pad with zeros if needed
            if len(point_sample) < points_per_sample:
                padding = points_per_sample - len(point_sample)
                point_sample = np.pad(point_sample, ((0, padding), (0, 0)), 'constant')
                color_sample = np.pad(color_sample, ((0, padding), (0, 0)), 'constant')
            
            point_clouds.append(point_sample)
            color_clouds.append(color_sample)
        
        # Stop if we've collected enough samples
        if len(point_clouds) >= num_samples:
            break
    
    # If we don't have enough samples, pad with zero samples
    if len(point_clouds) < num_samples:
        needed = num_samples - len(point_clouds)
        zero_points = np.zeros((points_per_sample, 3))
        zero_colors = np.zeros((points_per_sample, 3))
        
        for _ in range(needed):
            point_clouds.append(zero_points)
            color_clouds.append(zero_colors)
    
    # Trim to exact number of samples
    point_clouds = point_clouds[:num_samples]
    color_clouds = color_clouds[:num_samples]
    
    # Get object name from input path
    object_name = os.path.basename(os.path.normpath(input_dir))
    
    # Create output filename
    output_filename = f"{object_name}_{num_samples}_{points_per_sample}.h5"
    output_path = os.path.join(output_dir, output_filename)
    
    # Save to HDF5
    with h5py.File(output_path, 'w') as f:
        f.create_dataset("point_clouds", data=np.asarray(point_clouds))
        f.create_dataset("color_clouds", data=np.asarray(color_clouds))
    
    print(f"Successfully saved {num_samples} samples to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Process point cloud files into fixed-size samples.')
    parser.add_argument('object_pointcloud_files_path', type=str, 
                        help='Directory containing PCD files')
    parser.add_argument('desired_number_of_points_per_sample', type=int,
                        help='Number of points per sample')
    parser.add_argument('desired_number_of_object_samples', type=int,
                        help='Total number of samples to generate')
    parser.add_argument('output_folder', type=str,
                        help='Folder to save the output HDF5 file')
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.object_pointcloud_files_path):
        print(f"Error: Directory not found: {args.object_pointcloud_files_path}")
        print("\nExample usage:")
        print("python process_pointclouds.py /path/to/pcd/files 1024 100 /output/folder")
        return
    
    if not os.path.isdir(args.output_folder):
        print(f"Error: Output directory not found: {args.output_folder}")
        print("\nExample usage:")
        print("python process_pointclouds.py /path/to/pcd/files 1024 100 /output/folder")
        return
    
    if args.desired_number_of_points_per_sample <= 0:
        print("Error: Points per sample must be a positive integer")
        print("\nExample usage:")
        print("python process_pointclouds.py /path/to/pcd/files 1024 100 /output/folder")
        return
    
    if args.desired_number_of_object_samples <= 0:
        print("Error: Number of samples must be a positive integer")
        print("\nExample usage:")
        print("python process_pointclouds.py /path/to/pcd/files 1024 100 /output/folder")
        return
    
    # Process the point clouds
    process_point_clouds(
        args.object_pointcloud_files_path,
        args.desired_number_of_points_per_sample,
        args.desired_number_of_object_samples,
        args.output_folder
    )

if __name__ == "__main__":
    main()