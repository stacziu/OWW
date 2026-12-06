#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>

#include <omp.h>

#include "mandelbrot.h"

int main()
{
  int width = 4000;
  int height = 4000;
  int max_iterations = 500;

  std::vector<int> results(width * height);

  double x_min = -2.0;
  double x_max = 1.0;
  double y_min = -1.5;
  double y_max = 1.5;

  auto start = std::chrono::high_resolution_clock::now();
  // first half
  generate_mandelbrot_set(width, height, max_iterations, x_min, x_max, y_min, y_max, 0, height / 2, results);
  // second half
  generate_mandelbrot_set(width, height, max_iterations, x_min, x_max, y_min, y_max, height / 2, height, results);
  auto end = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> elapsed = end - start;

  std::ofstream file("mandelbrot.bin", std::ios::binary);

  file.write(
      reinterpret_cast<const char *>(results.data()),
      results.size() * sizeof(int));

  file.close();
  return 0;
}