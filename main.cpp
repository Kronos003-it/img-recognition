#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <cmath>
#include <omp.h>

namespace fs = std::filesystem;
using namespace cv;
using namespace std;

// Algorithm 1: Calculate (x - y)^2 for two pixels
float algorithm1(uint8_t x, uint8_t y) {
    float diff = (float)x - (float)y;
    return diff * diff;
}

// Algorithm 2: Compare 1D arrays (rows) using OpenMP
float algorithm2(const vector<uint8_t>& X, const vector<uint8_t>& Y) {
    float sum_differences = 0;
    int size = X.size();
    
    #pragma omp parallel for reduction(+:sum_differences)
    for(int i = 0; i < size; i++) {
        sum_differences += algorithm1(X[i], Y[i]);
    }
    return sum_differences;
}

// Algorithm 3: Compare 2D arrays using OpenMP and return Euclidean Distance (Ed2)
float algorithm3(const vector<vector<uint8_t>>& X, const vector<vector<uint8_t>>& Y) {
    float total_sum = 0;
    int rows = X.size();
    
    #pragma omp parallel for reduction(+:total_sum)
    for(int j = 0; j < rows; j++) {
        total_sum += algorithm2(X[j], Y[j]);
    }
    return sqrt(total_sum);
}

// Helper for Algorithm 4: Convert Mat to 2D Array
vector<vector<uint8_t>> imageTo2DArray(const Mat& img) {
    int rows = img.rows;
    int cols = img.cols;
    vector<vector<uint8_t>> arr(rows, vector<uint8_t>(cols));
    
    for(int j = 0; j < rows; j++) {
        for(int i = 0; i < cols; i++) {
            arr[j][i] = img.at<uint8_t>(j, i);
        }
    }
    return arr;
}

// Algorithm 4 & 5 Combined: Open images, convert to 2D, run Alg 3, return Percentage Distance
float algorithm5(const string& pathX, const string& pathY, int expected_width, int expected_height) {
    Mat imgX = imread(pathX, IMREAD_GRAYSCALE);
    Mat imgY = imread(pathY, IMREAD_GRAYSCALE);
    
    if (imgX.empty() || imgY.empty()) return -1; // Error handling
    
    // Ensure dimensions match
    resize(imgX, imgX, Size(expected_width, expected_height));
    resize(imgY, imgY, Size(expected_width, expected_height));
    
    vector<vector<uint8_t>> arrayX = imageTo2DArray(imgX);
    vector<vector<uint8_t>> arrayY = imageTo2DArray(imgY);
    
    // Call Alg 3
    float Ed2 = algorithm3(arrayX, arrayY);
    
    float percentage_distance = Ed2 / (expected_width * expected_height);
    return percentage_distance;
}

int main() {
    cout << "Starting Parallel Comparison..." << endl;
    
    // 1. Setup paths (Update these for your Mac)
    string queryPath = "/Users/mac/Desktop/img_11.jpg";
    string datasetDir = "/Users/mac/Desktop/dataset";
    
    int img_width = 28;
    int img_height = 28;
    
    // Read the dataset folder
    vector<string> datasetPaths;
    for (const auto& entry : fs::directory_iterator(datasetDir)) {
        datasetPaths.push_back(entry.path().string());
    }
    
    int num_training_elements = datasetPaths.size();
    if (num_training_elements == 0) {
        cout << "Dataset folder is empty!" << endl;
        return -1;
    }

    // Variables for finding the minimum and calculating confidence
    float min_distance = 1e12;
    float sum_distances = 0;
    string best_match = "";

    // Removed reduction(min:min_distance) to prevent the race condition
    #pragma omp parallel for reduction(+:sum_distances)
    for (int i = 0; i < num_training_elements; i++) {
        string targetPath = datasetPaths[i];
        
        // Execute Algorithm 5
        float dist = algorithm5(queryPath, targetPath, img_width, img_height);
        
        if (dist >= 0) {
            sum_distances += dist;
            
            // Critical section forces threads to take turns updating the winner
            #pragma omp critical
            {
                cout << "Compared with: " << fs::path(targetPath).filename().string() 
                     << " | Percentage Distance: " << dist << endl;
                     
                // Safely update both the score AND the name at the exact same time
                if (dist > 0 && dist < min_distance) {
                    min_distance = dist;
                    best_match = fs::path(targetPath).filename().string();
                }
            }
        }
    }

    // Formula: 1 - [ Min / (Sum * N_Elements) ]
    float confidence = 1.0f - (min_distance / (sum_distances * num_training_elements));

    cout << "\n=========================================" << endl;
    cout << "FINAL KNN RESULTS" << endl;
    cout << "=========================================" << endl;
    cout << "Best Match (Nearest Neighbor): " << best_match << endl;
    cout << "Minimum Percentage Distance:   " << min_distance << endl;
    cout << "Confidence of Result:          " << (confidence * 100.0f) << "%" << endl;
    cout << "=========================================" << endl;

    return 0;
}