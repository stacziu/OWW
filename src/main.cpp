
#include "mandelbrot.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

int main()
{
  const int width = 4000;
  const int height = 4000;
  const int max_iterations = 500;
  const int repetitions = 5;

  const double x_min = -2.0;
  const double x_max = 1.0;
  const double y_min = -1.5;
  const double y_max = 1.5;

  omp_set_num_threads(12);

  std::vector<int> results(width * height);

  double total_symmetry = 0.0;

  for (int i = 0; i < repetitions; ++i)
  {
    auto start = std::chrono::steady_clock::now();

    generate_mandelbrot_set(
        width, height, max_iterations,
        x_min, x_max, y_min, y_max,
        results);

    auto end = std::chrono::steady_clock::now();

    double elapsed =
        std::chrono::duration<double>(end - start).count();

    total += elapsed;

    std::cout << "Z symetria, proba " << i + 1
              << ": " << elapsed << " s\n";
  }

  double average = total / repetitions;

  std::cout << "\n--- PODSUMOWANIE ---\n";

  std::cout << "Srednia z symetria: "
            << average << " s\n";
  return 0;
}
