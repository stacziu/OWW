#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>

#include <omp.h>

#include "mandelbrot.h"

int main()
{
  constexpr int num_threads = 12;
  int width = 4000;
  int height = 4000;
  int max_iterations = 500;

  std::vector<int> results(width * height);

  double x_min = -2.0;
  double x_max = 1.0;
  double y_min = -1.5;
  double y_max = 1.5;

  omp_set_num_threads(num_threads);

  constexpr int benchmark_runs = 5;
  std::chrono::duration<double> total_elapsed{0};

  for (int run = 0; run < benchmark_runs; ++run)
  {
    auto start = std::chrono::steady_clock::now();
    generate_mandelbrot_set(width, height, max_iterations, x_min, x_max, y_min, y_max, 0, height / 2, results);
    generate_mandelbrot_set(width, height, max_iterations, x_min, x_max, y_min, y_max, height / 2, height, results);
    // generate_mandelbrot_set(width, height, max_iterations, x_min, x_max, y_min, y_max, 0, height, results);
    auto end = std::chrono::steady_clock::now();

    total_elapsed += end - start;
  }

  std::cout << "Average generation time over " << benchmark_runs << " runs: "
            << total_elapsed.count() / benchmark_runs << " seconds\n for " << num_threads << " threads." << std::endl;

  std::ofstream file("mandelbrot.bin", std::ios::binary);

  file.write(
      reinterpret_cast<const char *>(results.data()),
      results.size() * sizeof(int));

  file.close();
  return 0;
}