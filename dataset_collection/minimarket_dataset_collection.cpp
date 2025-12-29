/*
This file is used to capture RGB-D images from 8 RealSense cameras to collect the dataset.
It also controls the stepper motor and the LED array to change the angle of the table carrying
the object to be scanned and vary the light intensity.
The CAD files for the setup are provided in the same repository for future replication.
*/


// cam1 serial: 832412070139 D435
// cam2 serial: 843112071513 D435
// cam3 serial: 821212060367 D415

// cam4 serial: 843112070818 D435
// cam5 serial: 949122070833 D435
// cam6 serial: 048622071272 D435i
// cam7 serial: 002422061819 D415

// cam8 serial: 141222071925 D435

//
// to run in the build directory: cmake .. && make -j20 && ./minimarket_dataset_collection /dev/ttyUSB0 5 5 1 mug -0.1 0.1 -0.1 0.1 0 0.12 1 2048

// cmake .. && make -j20 && ./minimarket_dataset_collection /dev/ttyUSB0 50 3 1 coffee_kenco_1200 -0.05 0.05 -0.05 0.05 0 0.17 1 2048

#include <librealsense2/rs.hpp>     // Include RealSense Cross Platform API
//#include "include/example.hpp"              // Include short list of convenience functions for rendering

#include <map>
#include <vector>

#include <algorithm>            // std::min, std::max

#include <opencv2/opencv.hpp>

#include <iostream>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/common/common_headers.h>
#include <pcl/common/transforms.h>
#include <Eigen/Dense>

#include <pcl/point_types.h>
#include <pcl/PCLPointCloud2.h>
#include <pcl/conversions.h>
#include <pcl/visualization/cloud_viewer.h>


#include <iostream>
#include <string>
#include <fstream>
#include <math.h>
#include <unistd.h>

#include "include/useful_implementations.h"

#include <pcl/ModelCoefficients.h>
#include <pcl/point_types.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/features/normal_3d.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>
#include <time.h>

#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <time.h>
#include <pcl/common/transforms.h>


#include <pcl/search/search.h>
#include <pcl/search/kdtree.h>
#include <pcl/features/normal_3d.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/region_growing.h>
#include <pcl/pcl_config.h>

#include <fcntl.h> // Contains file controls like O_RDWR
#include <errno.h> // Error integer and strerror() function
#include <termios.h> // Contains POSIX terminal control definitions
#include <unistd.h> // write(), read(), close()

#include <chrono>
#include <sys/ioctl.h>


typedef pcl::PointXYZRGB P_pcl;
typedef pcl::PointCloud<P_pcl> point_cloud;
typedef point_cloud::Ptr ptr_cloud;

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_1_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_1_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_1_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_2_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_2_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_2_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_3_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_3_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_3_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_4_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_4_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_4_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_5_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_5_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_5_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_6_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_6_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_6_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_7_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_7_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_7_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_8_cloud                 (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_8_cloud_transformed     (new pcl::PointCloud<pcl::PointXYZRGB>);
pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_8_cloud_transformed_reduced     (new pcl::PointCloud<pcl::PointXYZRGB>);


pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_augmented               (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointCloud<pcl::PointXYZRGB>::Ptr   centroid_points                (new pcl::PointCloud<pcl::PointXYZRGB>);

pcl::PointXYZRGB  point_xyz_rgb;

Eigen::Matrix4d rs_cam_1_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_2_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_3_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_4_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_5_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_6_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_7_to_table_frame_transformation;
Eigen::Matrix4d rs_cam_8_to_table_frame_transformation;


Eigen::Matrix4d to_table_frame_transformation;


Eigen::Matrix4d h_trans1, h_trans2, h_trans3, h_trans4, h_trans5; // homogeneous transformations
Eigen::Vector3d translation, zero_translation;
Eigen::Matrix3d rotation = Eigen::MatrixXd::Identity(3,3);
Eigen::Matrix3d rot;
Eigen::Vector3d trans;


std::vector<double> cluster_x_min, cluster_x_max, cluster_y_min, cluster_y_max, cluster_z_min, cluster_z_max;
double x_min, x_max, y_min, y_max, z_min, z_max;

int counter_002422061819 = 0;
int counter_821212060367 = 0;
using namespace cv;

// Get RGB values based on normals - texcoords, normals value [u v]
std::tuple<uint8_t, uint8_t, uint8_t> get_texcolor(rs2::video_frame texture, rs2::texture_coordinate texcoords){
    
    const int w = texture.get_width(), h = texture.get_height();
    
    // convert normals [u v] to basic coords [x y]
    int x = std::min(std::max(int(texcoords.u*w + .5f), 0), w - 1);
    int y = std::min(std::max(int(texcoords.v*h + .5f), 0), h - 1);

    int idx = x * texture.get_bytes_per_pixel() + y * texture.get_stride_in_bytes();
    const auto texture_data = reinterpret_cast<const uint8_t*>(texture.get_data());
    return std::tuple<uint8_t, uint8_t, uint8_t>(texture_data[idx], texture_data[idx+1], texture_data[idx+2]);
}

ptr_cloud points_to_pcl(const rs2::points& points, const rs2::video_frame& color){

    // OpenCV Mat for showing the rgb color image, just as part of processing
    //Mat colorr(Size(640, 480), CV_8UC3, (void*)color.get_data(), Mat::AUTO_STEP);
    //namedWindow("Display Image", WINDOW_AUTOSIZE );
    //imshow("Display Image", colorr);
        
    auto sp = points.get_profile().as<rs2::video_stream_profile>();
    ptr_cloud cloud(new point_cloud);
    
    // Config of PCL Cloud object
    cloud->width = static_cast<uint32_t>(sp.width());
    cloud->height = static_cast<uint32_t>(sp.height());
    cloud->is_dense = false;
    cloud->points.resize(points.size());

    auto tex_coords = points.get_texture_coordinates();
    auto vertices = points.get_vertices();

    // Iterating through all points and setting XYZ coordinates
    // and RGB values
    for (int i = 0; i < points.size(); ++i){
		cloud->points[i].x = vertices[i].x;
		cloud->points[i].y = vertices[i].y;
		cloud->points[i].z = vertices[i].z;

		std::tuple<uint8_t, uint8_t, uint8_t> current_color;
		current_color = get_texcolor(color, tex_coords[i]);

		cloud->points[i].r = std::get<0>(current_color);
		cloud->points[i].g = std::get<1>(current_color);
		cloud->points[i].b = std::get<2>(current_color);
    }
   return cloud;
}

pcl::PointCloud<pcl::PointXYZRGB>::Ptr get_pc_from_cam_serial(std::string serial, float z_cutoff_min, float z_cutoff_max){
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_point_cloud  (new pcl::PointCloud<pcl::PointXYZRGB>);
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr   rs_cam_point_cloud_reduced  (new pcl::PointCloud<pcl::PointXYZRGB>);
	rs2::context                          ctx;        // Create librealsense context for managing devices
	std::map<std::string, rs2::colorizer> colorizers; // Declare map from device serial number to colorizer (utility class to convert depth data RGB colorspace)
    std::vector<rs2::pipeline>            pipelines;
		
    // Declare pointcloud object, for calculating pointclouds and texture mappings
    rs2::pointcloud pc;
    // We want the points object to be persistent so we can display the last cloud when a frame drops
    rs2::points points;

	rs2::pipeline pipe(ctx);
	rs2::config cfg;
	
	
	cfg.enable_device(serial);
	std::cout << serial << std::endl;
	//pipe.start(cfg);
	rs2::device dev= pipe.start(cfg).get_device();
	
	//if(serial == "002422061819" ){counter_002422061819++;std::cout<<"counter: "<<counter_002422061819<<std::endl;}
	//if(serial == "821212060367" ){counter_821212060367++;std::cout<<"counter: "<<counter_821212060367<<std::endl;}
	
	//if( !(counter_002422061819 % 8) && serial == "002422061819"  ){std::cout << "resetting hardware "<< serial << std::endl;dev.hardware_reset();}
	//if( !(counter_821212060367 % 8) && serial == "821212060367"  ){std::cout << "resetting hardware "<< serial << std::endl;dev.hardware_reset();}

	// Get and discard 20 frames to allow time for the camera to get correct colors, reliable data
	for(int i=0;i<15;i++){
	
		// Map from each device's serial number to a different colorizer
		colorizers[serial] = rs2::colorizer();

		auto frames = pipe.wait_for_frames(150000);
		auto color = frames.get_color_frame();
		
		// Tell pointcloud object to map to this color frame
		pc.map_to(color);
		auto depth = frames.get_depth_frame();
		
		// Generate the pointcloud and texture mappings
		points = pc.calculate(depth);

		rs_cam_point_cloud = points_to_pcl(points, color);
	}
	pipe.stop();
	
	for(unsigned int j=0; j<rs_cam_point_cloud->size(); j++){
		if(rs_cam_point_cloud->points[j].z < z_cutoff_max and rs_cam_point_cloud->points[j].z > z_cutoff_min){
			rs_cam_point_cloud_reduced->points.push_back( rs_cam_point_cloud->points[j] );
		}
	}
	cout << rs_cam_point_cloud_reduced->size() << endl;
	rs_cam_point_cloud_reduced->width = rs_cam_point_cloud_reduced->size();
	rs_cam_point_cloud_reduced->height = 1;
	rs_cam_point_cloud_reduced->points.resize(rs_cam_point_cloud_reduced->size());
	return rs_cam_point_cloud_reduced;
}

pcl::PointCloud<pcl::PointXYZRGB>::Ptr reduce_point_cloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr input_cloud, float x_min, float x_max, float y_min, float y_max, float z_min, float z_max){
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr   reduced_point_cloud  (new pcl::PointCloud<pcl::PointXYZRGB>);
	pcl::PointXYZRGB  local_point_xyz_rgb;
	for(unsigned int j=0; j<input_cloud->size(); j++){
		if(input_cloud->points[j].x > x_min and input_cloud->points[j].x < x_max and 
		   input_cloud->points[j].y > y_min and input_cloud->points[j].y < y_max and
		   input_cloud->points[j].z > z_min and input_cloud->points[j].z < z_max){
			reduced_point_cloud->points.push_back( input_cloud->points[j] );
		}
	}
	cout << reduced_point_cloud->size() << endl;
	reduced_point_cloud->width = reduced_point_cloud->size();
	reduced_point_cloud->height = 1;
	reduced_point_cloud->points.resize(reduced_point_cloud->size());
	return reduced_point_cloud;
}




int main(int argc, char * argv[]) try
{
	std::cout << "PCL Version: " << PCL_VERSION_PRETTY << std::endl;
	std::cout << "VTK Version: " << vtkVersion::GetVTKVersion() << std::endl;


	// Serial port communication with Arduino
	char command[] = { '0','0','0','0'};
	
	char * device_id = argv[1];
	
	// Open the serial port. Change device path as needed (currently set to an standard FTDI USB-UART cable type device)
	//int serial_port = open("/dev/ttyUSB7", O_RDWR);
	int serial_port = open(device_id, O_RDWR);
	//int serial_port = open("/dev/Arduino_due", O_RDWR);
	// Clear buffers
	ioctl(serial_port, TCFLSH, 2);
	
	// Create new termios struct, we call it 'tty' for convention
	struct termios tty;

	// Read in existing settings, and handle any error
	if(tcgetattr(serial_port, &tty) != 0) {
			printf("Error %i from tcgetattr: %s\n", errno, strerror(errno));
			return 1;
	}
	
	tty.c_cflag &= ~PARENB; // Clear parity bit, disabling parity (most common)
	tty.c_cflag &= ~CSTOPB; // Clear stop field, only one stop bit used in communication (most common)
	tty.c_cflag &= ~CSIZE; // Clear all bits that set the data size 
	tty.c_cflag |= CS8; // 8 bits per byte (most common)
	tty.c_cflag &= ~CRTSCTS; // Disable RTS/CTS hardware flow control (most common)
	tty.c_cflag |= CREAD | CLOCAL; // Turn on READ & ignore ctrl lines (CLOCAL = 1)

	tty.c_lflag &= ~ICANON;
	tty.c_lflag &= ~ECHO; // Disable echo
	tty.c_lflag &= ~ECHOE; // Disable erasure
	tty.c_lflag &= ~ECHONL; // Disable new-line echo
	tty.c_lflag &= ~ISIG; // Disable interpretation of INTR, QUIT and SUSP
	tty.c_iflag &= ~(IXON | IXOFF | IXANY); // Turn off s/w flow ctrl
	tty.c_iflag &= ~(IGNBRK|BRKINT|PARMRK|ISTRIP|INLCR|IGNCR|ICRNL); // Disable any special handling of received bytes

	tty.c_oflag &= ~OPOST; // Prevent special interpretation of output bytes (e.g. newline chars)
	tty.c_oflag &= ~ONLCR; // Prevent conversion of newline to carriage return/line feed
	
	//tty.c_cc[VTIME] = 10;    // Wait for up to 1s (10 deciseconds), returning as soon as any data is received.
	tty.c_cc[VTIME] = 0;
	tty.c_cc[VMIN] = 0;

	// Set in/out baud rate to be 9600
	cfsetispeed(&tty, B9600);
	cfsetospeed(&tty, B9600);

	// Save tty settings, also checking for error
	if (tcsetattr(serial_port, TCSANOW, &tty) != 0) {
			printf("Error %i from tcsetattr: %s\n", errno, strerror(errno));
			return 1;
	}
	
	
	// Allocate memory for read buffer, set size according to your needs
	char read_buf [1];

	// Normally you wouldn't do this memset() call, but since we will just receive
	// ASCII data for this example, we'll set everything to 0 so we can
	// call printf() easily.
	memset(&read_buf, '\0', sizeof(read_buf));

	// Read bytes. The behaviour of read() (e.g. does it block?,
	// how long does it block for?) depends on the configuration
	// settings above, specifically VMIN and VTIME
	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	
	int num_bytes=0;
	

	std::chrono::steady_clock::time_point program_start = std::chrono::steady_clock::now();
	
	
	
	
	
	



	int samples_per_revolution = atoi(argv[2]);
	int samples_for_light_variation = atoi(argv[3]);
	int samples_for_noise_modeling = atoi(argv[4]);
	std::string object_name = argv[5];

	float bounding_box[6] = {atof(argv[6]), atof(argv[7]), atof(argv[8]), atof(argv[9]), atof(argv[10]), atof(argv[11])};

	int starting_with_angle = atoi(argv[12]);  // we use this in case the cameras stop, so that we don't start all over again, we just start from the angle where the interruption happened

	int minimum_point_size = atoi(argv[13]);

	cout << "device = " << device_id << endl;
	cout << "samples_per_revolution = " << samples_per_revolution << endl;
	cout << "samples_for_light_variation = " << samples_for_light_variation << endl;
	cout << "samples_for_noise_modeling = " << samples_for_noise_modeling << endl;
	cout << "object_name = " << object_name << endl;
	
	char system_command[256];
	snprintf(system_command, 256, "cd .. && mkdir -p  %s &", object_name.c_str());
	system(system_command);

	// stepper driver set to 10000 pulse/rev
	
	std::string file_name;

	int sample_counter=0;
	if(starting_with_angle>1){sample_counter = 8*(starting_with_angle-1)*samples_for_light_variation*samples_for_noise_modeling;}
	int total_number_of_samples = 8*samples_per_revolution*samples_for_light_variation*samples_for_noise_modeling;
	
	int angle = 0;
	int i=starting_with_angle, j=0, k=0;
	for(i=starting_with_angle; i<=samples_per_revolution; i++){
		angle=i*2;
		if( angle<10 ){strcpy(command, ("s00"+std::to_string(angle)).c_str());}                     //modified i*2 instead of i
		else if( angle>9 && angle<100 ){strcpy(command, ("s0"+std::to_string(angle)).c_str());}         //modified i*2 instead of i
		else if( angle>99 ){strcpy(command, ('s'+std::to_string(angle)).c_str());}                  //modified i*2 instead of i
		ioctl(serial_port, TCFLSH, 2);  // Clear buffers
		write(serial_port, command, sizeof(command));  // Write to serial port
		memset(&read_buf, '\0', sizeof(read_buf));
		num_bytes=0;
		while(num_bytes==0){
			num_bytes = read(serial_port, &read_buf, sizeof(read_buf));}
		
		
		for(j=0; j<samples_for_light_variation; j++){

			if( j==0 ){strcpy(command, ("l0"+std::to_string(40)).c_str());}
			//else if( j==1 ){strcpy(command, ("l0"+std::to_string(80)).c_str());}
			else if( j==1 ){strcpy(command, ("l"+std::to_string(140)).c_str());}          //modified
			//else if( j==2 ){strcpy(command, ('l'+std::to_string(120)).c_str());}
			else if( j==2 ){strcpy(command, ('l'+std::to_string(240)).c_str());}           //modified
			
			else if( j==3 ){strcpy(command, ('l'+std::to_string(160)).c_str());}
			else if( j==4 ){strcpy(command, ('l'+std::to_string(200)).c_str());}
			else if( j==5 ){strcpy(command, ('l'+std::to_string(240)).c_str());}
			ioctl(serial_port, TCFLSH, 2);  // Clear buffers
			write(serial_port, command, sizeof(command));  // Write to serial port
			memset(&read_buf, '\0', sizeof(read_buf));
			num_bytes=0;
			while(num_bytes==0){
				num_bytes = read(serial_port, &read_buf, sizeof(read_buf));}
			
			usleep(1000000); // sleep for 1 second

			for(k=0; k<samples_for_noise_modeling; k++){

				sample_counter++;
				cout << "CAM 1: sample number " << sample_counter << " out of " << total_number_of_samples << " | angle: " << i << ", light: " << j+1 << ", noise: " << k+1 << endl;
				rs_cam_1_cloud_transformed_reduced->clear();
				while(rs_cam_1_cloud_transformed_reduced->size() < minimum_point_size){
				rs_cam_1_cloud = get_pc_from_cam_serial("832412070139", 0.2, 0.6);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud1.pcd", *rs_cam_1_cloud);	
				rs_cam_1_cloud_transformed->clear();
				// cam1 with respect to rotary table top frame
				translation << -0.388,-0.0005,0.1007;
				h_trans1 << Rotz((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Roty((-90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_1_to_table_frame_transformation = h_trans1*h_trans2*h_trans3;
				to_table_frame_transformation = rs_cam_1_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_1_cloud, *rs_cam_1_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_1_cloud_transformed_reduced = reduce_point_cloud(rs_cam_1_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 2: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_2_cloud_transformed_reduced->clear();
				while(rs_cam_2_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_2_cloud = get_pc_from_cam_serial("843112071513", 0.2, 0.7);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud2.pcd", *rs_cam_2_cloud);	
				rs_cam_2_cloud_transformed->clear();
				// cam2 with respect to rotary table top frame
				translation << -0.2215,-0.2515,0.4794;
				h_trans1 << Roty((20)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotx((-20)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Rotz((-90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Rotx((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans5 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_2_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4*h_trans5;
				to_table_frame_transformation = rs_cam_2_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_2_cloud, *rs_cam_2_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_2_cloud_transformed_reduced = reduce_point_cloud(rs_cam_2_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 3: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_3_cloud_transformed_reduced->clear();
				while(rs_cam_3_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_3_cloud = get_pc_from_cam_serial("821212060367", 0.3, 1.0);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud3.pcd", *rs_cam_3_cloud);	
				rs_cam_3_cloud_transformed->clear();
				// cam3 with respect to rotary table top frame
				translation << 0.3658,-0.275,0.4875;
				h_trans1 << Roty((-30)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotx((-50)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Rotz((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Rotx((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans5 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_3_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4*h_trans5;
				to_table_frame_transformation = rs_cam_3_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_3_cloud, *rs_cam_3_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_3_cloud_transformed_reduced = reduce_point_cloud(rs_cam_3_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 4: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_4_cloud_transformed_reduced->clear();
				while(rs_cam_4_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_4_cloud = get_pc_from_cam_serial("843112070818", 0.2, 0.7);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud4.pcd", *rs_cam_4_cloud);	
				rs_cam_4_cloud_transformed->clear();
				// cam4 with respect to rotary table top frame
				translation << 0.413,0.285,0.0719;
				h_trans1 << Rotz((55)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotx((35)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Roty((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Rotx((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans5 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_4_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4*h_trans5;
				to_table_frame_transformation = rs_cam_4_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_4_cloud, *rs_cam_4_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_4_cloud_transformed_reduced = reduce_point_cloud(rs_cam_4_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 5: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_5_cloud_transformed_reduced->clear();
				while(rs_cam_5_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_5_cloud = get_pc_from_cam_serial("949122070833", 0.2, 0.7);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud5.pcd", *rs_cam_5_cloud);	
				rs_cam_5_cloud_transformed->clear();
				// cam5 with respect to rotary table top frame
				translation << -0.1367,0.339,0.432;
				h_trans1 << Roty((10)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotx((45)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Rotx((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Rotz((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans5 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_5_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4*h_trans5;
				to_table_frame_transformation = rs_cam_5_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_5_cloud, *rs_cam_5_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_5_cloud_transformed_reduced = reduce_point_cloud(rs_cam_5_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 6: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_6_cloud_transformed_reduced->clear();
				while(rs_cam_6_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_6_cloud = get_pc_from_cam_serial("048622071272", 0.2, 0.7);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud6.pcd", *rs_cam_6_cloud);	
				rs_cam_6_cloud_transformed->clear();
				// cam6 with respect to rotary table top frame
				translation << -0.0605,-0.0325,0.508;
				h_trans1 << Rotz((-90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotx((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_6_to_table_frame_transformation = h_trans1*h_trans2*h_trans3;
				to_table_frame_transformation = rs_cam_6_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_6_cloud, *rs_cam_6_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_6_cloud_transformed_reduced = reduce_point_cloud(rs_cam_6_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 7: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_7_cloud_transformed_reduced->clear();
				while(rs_cam_7_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_7_cloud = get_pc_from_cam_serial("002422061819", 0.3, 1.0);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud4.pcd", *rs_cam_7_cloud);	
				rs_cam_7_cloud_transformed->clear();
				// cam7 with respect to rotary table top frame
				translation << -0.387,0.2972,0.3847;
				h_trans1 << Rotx((30)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Roty((45)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Rotx((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Rotz((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans5 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_7_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4*h_trans5;
				to_table_frame_transformation = rs_cam_7_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_7_cloud, *rs_cam_7_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_7_cloud_transformed_reduced = reduce_point_cloud(rs_cam_7_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}

				sample_counter++;
				cout << "CAM 8: sample number " << sample_counter << " out of " << total_number_of_samples << endl;
				rs_cam_8_cloud_transformed_reduced->clear();
				while(rs_cam_8_cloud_transformed_reduced->size()  < minimum_point_size){
				rs_cam_8_cloud = get_pc_from_cam_serial("141222071925", 0.2, 0.7);
				//pcl::io::loadPCDFile<pcl::PointXYZRGB> ("cloud8.pcd", *rs_cam_8_cloud);	
				rs_cam_8_cloud_transformed->clear();
				// cam8 with respect to rotary table top frame
				translation << 0.2187,0.1072,0.4963;
				h_trans1 << Rotx((-30)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans2 << Rotz((90)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans3 << Rotx((180)*M_PI/180), zero_translation ,0,0,0,1;
				h_trans4 << Eigen::MatrixXd::Identity(3,3), -translation, 0,0,0,1;
				rs_cam_8_to_table_frame_transformation = h_trans1*h_trans2*h_trans3*h_trans4;
				to_table_frame_transformation = rs_cam_8_to_table_frame_transformation.inverse();
				pcl::transformPointCloud (*rs_cam_8_cloud, *rs_cam_8_cloud_transformed, to_table_frame_transformation);
				// remove non-object related points
				rs_cam_8_cloud_transformed_reduced = reduce_point_cloud(rs_cam_8_cloud_transformed, bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3], bounding_box[4], bounding_box[5]);
				}


				



				*rs_cam_augmented =  *rs_cam_1_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_2_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_3_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_4_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_5_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_6_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_7_cloud_transformed_reduced;
				*rs_cam_augmented += *rs_cam_8_cloud_transformed_reduced;
				
				

				//pcl::io::savePCDFileASCII("cloud1.pcd", *rs_cam_1_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud2.pcd", *rs_cam_2_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud3.pcd", *rs_cam_3_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud4.pcd", *rs_cam_4_cloud_transformed);
				//pcl::io::savePCDFileASCII("cloud1.pcd", *rs_cam_5_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud2.pcd", *rs_cam_6_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud3.pcd", *rs_cam_7_cloud_transformed);				
				//pcl::io::savePCDFileASCII("cloud4.pcd", *rs_cam_8_cloud_transformed);
				
				
				file_name = "../"+object_name+"/angle_"+std::to_string(i)+"_light_"+std::to_string(j+1)+"_noise_"+std::to_string(k+1);
				

				pcl::io::savePCDFileASCII((file_name+"_cam1.pcd").c_str(), *rs_cam_1_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam2.pcd").c_str(), *rs_cam_2_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam3.pcd").c_str(), *rs_cam_3_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam4.pcd").c_str(), *rs_cam_4_cloud_transformed_reduced);
				pcl::io::savePCDFileASCII((file_name+"_cam5.pcd").c_str(), *rs_cam_5_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam6.pcd").c_str(), *rs_cam_6_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam7.pcd").c_str(), *rs_cam_7_cloud_transformed_reduced);				
				pcl::io::savePCDFileASCII((file_name+"_cam8.pcd").c_str(), *rs_cam_8_cloud_transformed_reduced);
				pcl::io::savePCDFileASCII((file_name+"_augmented.pcd").c_str(), *rs_cam_augmented);				
	
			}// noise samples end
		}//light variations samples end
	}//rotations end



	strcpy(command, "l000");
	ioctl(serial_port, TCFLSH, 2);  // Clear buffers
	write(serial_port, command, sizeof(command));  // Write to serial port
	memset(&read_buf, '\0', sizeof(read_buf));
	num_bytes=0;
	while(num_bytes==0){
		num_bytes = read(serial_port, &read_buf, sizeof(read_buf));}
	
	strcpy(command, "s000");
	ioctl(serial_port, TCFLSH, 2);  // Clear buffers
	write(serial_port, command, sizeof(command));  // Write to serial port
	memset(&read_buf, '\0', sizeof(read_buf));
	num_bytes=0;
	while(num_bytes==0){
		num_bytes = read(serial_port, &read_buf, sizeof(read_buf));}

	close(serial_port);


	
	
	std::chrono::steady_clock::time_point program_end = std::chrono::steady_clock::now();
	std::cout << "time elapsed = "<< std::chrono::duration_cast<std::chrono::seconds>(program_end - program_start).count() << std::endl;
	



	pcl::visualization::PCLVisualizer::Ptr viewer (new pcl::visualization::PCLVisualizer ("Viewer"));
	viewer->setBackgroundColor (255, 255, 255);
	viewer->addPointCloud<pcl::PointXYZRGB> (rs_cam_augmented, "scene cloud");
	viewer->setPointCloudRenderingProperties (pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, "scene cloud");
	viewer->addCoordinateSystem (0.5);
	viewer->initCameraParameters();
	viewer->setCameraPosition(-0.392317, 0.44078, 0.589214,       0.207962, 0.121387, 0.524708,    0.0571974, -0.0932543, 0.993998, 0);
	std::vector<pcl::visualization::Camera> cam;
	
	/*
	for(unsigned int j=0; j<centroid_points->size(); j++){
		std::string ss;
		ss = "centroid" + j;
		viewer->addSphere (centroid_points->points[j], 0.005, 0,0,0, ss);
		ss = "strawberry" + j;
		
		pcl::PointXYZ point1(cluster_x_min[j], cluster_y_min[j], cluster_z_min[j]);
		pcl::PointXYZ point2(cluster_x_min[j], cluster_y_min[j], cluster_z_max[j]);
		pcl::PointXYZ point3(cluster_x_min[j], cluster_y_max[j], cluster_z_min[j]);
		pcl::PointXYZ point4(cluster_x_min[j], cluster_y_max[j], cluster_z_max[j]);
		pcl::PointXYZ point5(cluster_x_max[j], cluster_y_min[j], cluster_z_min[j]);
		pcl::PointXYZ point6(cluster_x_max[j], cluster_y_min[j], cluster_z_max[j]);
		pcl::PointXYZ point7(cluster_x_max[j], cluster_y_max[j], cluster_z_min[j]);
		pcl::PointXYZ point8(cluster_x_max[j], cluster_y_max[j], cluster_z_max[j]);
		
		
		//viewer->addCube (cluster_x_min[j], cluster_x_max[j], cluster_y_min[j], cluster_y_max[j], cluster_z_min[j], cluster_z_max[j], 0.5,0.5,0.5, ss);
		viewer->addLine (point1, point2, 0,0,0, ss+"l1");
		viewer->addLine (point3, point4, 0,0,0, ss+"l2");
		viewer->addLine (point5, point6, 0,0,0, ss+"l3");
		viewer->addLine (point7, point8, 0,0,0, ss+"l4");
		
		viewer->addLine (point1, point5, 0,0,0, ss+"l5");
		viewer->addLine (point2, point6, 0,0,0, ss+"l6");
		viewer->addLine (point3, point7, 0,0,0, ss+"l7");
		viewer->addLine (point4, point8, 0,0,0, ss+"l8");
		
		viewer->addLine (point1, point3, 0,0,0, ss+"l9");
		viewer->addLine (point2, point4, 0,0,0, ss+"l10");
		viewer->addLine (point5, point7, 0,0,0, ss+"l11");
		viewer->addLine (point6, point8, 0,0,0, ss+"l12");
	}
	*/
	while ( !viewer->wasStopped() ){
		//viewer->spinOnce();
		viewer->spin();
		//viewer->getCameras(cam);
		//cout << "Cam: " << endl 
		//   << " - pos: (" << cam[0].pos[0] << ", "    << cam[0].pos[1] << ", "    << cam[0].pos[2] << ")" << endl 
		//   << " - focal: ("   << cam[0].focal[0] << ", "  << cam[0].focal[1] << ", "  << cam[0].focal[2] << ")"   << endl
		//   << " - view: ("    << cam[0].view[0] << ", "   << cam[0].view[1] << ", "   << cam[0].view[2] << ")"    << endl ;
	}
        
    

    return EXIT_SUCCESS;
}
catch (const rs2::error & e)
{
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
    return EXIT_FAILURE;
}
catch (const std::exception & e)
{
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
}
