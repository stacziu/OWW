#pragma once

#include <vector>
#include <immintrin.h>

double pixel_to_x(
    int pixel_x,
    int width,
    double x_min,
    double x_max);

double pixel_to_y(
    int pixel_y,
    int height,
    double y_min,
    double y_max);

void iterate(
    double &real,
    double &imag,
    double c_real,
    double c_imag);

bool is_escaped(
    double real,
    double imag);

int calculate_pixel(
    int max_iterations,
    double c_real,
    double c_imag);

void calculate_pixels(
    int max_iterations,
    const __m256d &cr,
    const __m256d &ci,
    int *results);

bool is_main_cardioid_or_period2_bulb(
    double c_real,
    double c_imag);

void generate_mandelbrot_rows(
    int width,
    int height,
    int max_iterations,
    double x_min,
    double x_max,
    double y_min,
    double y_max,
    int start_row,
    int end_row,
    std::vector<int> &results);