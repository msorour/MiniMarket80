First prepare and install dependencies for the conda environment conda_env:
cd ~/MiniMarket80/segmentation/
conda env create -f conda_env.yml --name conda_env
conda activate conda_en


Second download and unzip the raw dataset from link below and place the unzipped raw dataset in the folder ~/MiniMarket80/raw_dataset
https://www.kaggle.com/datasets/mohamedsorour/minimarket80


Third process the raw files to generate the object segmentation dataset:
cd ~/MiniMarket80/dataset_processing/

For a complete set of object samples to use to generate a segmentation sample run each of the following (one of these will be the target object and the others will be aliens):

python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/biscuit_spread_lotus_400gm_5410126116953/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/honey_rowse_340gm_5011273047215/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hot_choc_cadbury_bournville_cocoa_ideal_for_baking_250gm_5034660021445/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/jam_hartleys_strawberry_300gm_5060391624518/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/ketchup_heinz_400ml_8715700124728/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/pasta_napolina_rigatoni_no_38_500gm_5000232024725/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/pasta_napolina_penne_no_50_500gm_5000232024442/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/shampoo_head_and_shoulders_classic_225ml_4084500015012/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/soap_bar_dove_original_beauty_cream_bar_6x_90gm_8720181218293/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/tomato_sauce_dolmio_7_vegetables_tomato_and_chilli_pasta_sauce_350gm_4002359015373/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/

python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/jam_hartleys_apricot_300gm_5060391624495/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hot_choc_cadbury_250gm_5034660021537/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/hazelnut_cocoa_spread_nutella_200gm_80135463/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/crunchy_peanut_butter_sunpat_400gm_5060391623092/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/

If this work was useful to you, consider citing the paper below:
@Article{ai7030096,
AUTHOR = {Sorour, Mohamed and Rattray, Emma and Syahrulfath, Arfa and Jaramillo, Jorge and Lin, Saravut and Webb, Barbara},
TITLE = {The MiniMarket80 Dataset for Evaluation of Unique Item Segmentation in Point Clouds},
JOURNAL = {AI},
VOLUME = {7},
YEAR = {2026},
NUMBER = {3},
ARTICLE-NUMBER = {96},
URL = {https://www.mdpi.com/2673-2688/7/3/96},
ISSN = {2673-2688},
DOI = {10.3390/ai7030096}
}
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/coffee_instant_kenco_millicano_americano_100gm_8711000519141/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/cereal_kelloggs_crunchy_nut_honey_and_nut_300gm_5053827209762/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/biscuits_belvita_breakfast_biscuits_golden_oats_5_pack_225gm_7622210740458/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/cereal_nesquick_chocolate_and_banana_pillows_350gm_7613287087713/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/coffee_nescafe_3in1_original_6cups_7613038575650/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/
python 1_generate_object_pc_dataset_hdf5.py ~/MiniMarket80/raw_dataset/condiments_salt_saxa_fine_sea_salt_350gm_5019989103096/ 2048 1000 ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/

Visualize object dataset sample:
python 2_visualize_object_samples_from_hdf5.py ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/biscuit_spread_lotus_400gm_5410126116953_1000_2048.h5 --axes_font_size 22 --point_size 10

Generate segmentation dataset for a target object (biscuit_spread_lotus_400gm_5410126116953_1000_2048), this will automatically be placed in the folder ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/
python 3_generate_segmentation_dataset_hdf5.py ~/MiniMarket80/processed_object_dataset/object_dataset_with_1000_samples_each_2048_points/ biscuit_spread_lotus_400gm_5410126116953_1000_2048 ~/MiniMarket80/segmentation/object_segmentation_dataset/20480 --max_aliens 9 --orientation_samples 10 --desired_samples 10000 --points_per_sample 20480 --no_target_percent 5

Visualize the segmentation dataset generated and the segmentation mask:
python 4_visualize_segmentation_samples_from_hdf5.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5  --axes_font_size 28 --point_size 3.0

We have now generated the segmentation dataset (biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5) for the target object (biscuit_spread_lotus_400gm_5410126116953) and are ready for training ...
To train the PointeNet network:
python item_pointeNet_segmentation.py ~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 ~/MiniMarket80/segmentation/object_segmentation_models/ --batch_size 8 --epochs 1

The model will be placed in the folder ~/MiniMarket80/segmentation/object_segmentation_models/

To run inference using the saved model on a validation sample (index 17) and on a realworld scene (realworld_scene_7_cropped.pcd):
python item_pointeNet_inference.py \
~/MiniMarket80/segmentation/object_segmentation_models/pointenet_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1/pointenet_biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000_model_1.pth \
~/MiniMarket80/segmentation/object_segmentation_dataset/20480/biscuit_spread_lotus_400gm_5410126116953_1000_2048_segmentation_20480_10000.h5 \
~/MiniMarket80/segmentation/realworld_pointcloud_scenes/realworld_scene_7_cropped.pcd \
--input_size 20480 --sample_idx 17

