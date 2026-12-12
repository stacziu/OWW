#include "mandelbrot.h"
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <omp.h>

int main()
{
  const int width = 4000;
  const int height = 4000;
  const int max_iterations = 500;

  const double x_min = -2.0;
  const double x_max = 1.0;
  const double y_min = -1.5;
  const double y_max = 1.5;

  omp_set_num_threads(12);

  std::vector<int> results_full(
      static_cast<std::size_t>(width) * height);

  std::vector<int> results_combined(
      static_cast<std::size_t>(width) * height);

  // Obliczenie całego obrazu.
  generate_mandelbrot_rows(
      width,
      height,
      max_iterations,
      x_min,
      x_max,
      y_min,
      y_max,
      0,
      height,
      results_full);

  std::cout << "Obliczono caly obraz." << std::endl;

  // Symulacja podziału pracy przez MPI.
  const int boundaries[] = {
      0, 123, 240, 2000, height};

  for (int i = 0; i < 4; ++i)
  {
    int start_row = boundaries[i];
    int end_row = boundaries[i + 1];

    std::vector<int> results_part(
        static_cast<std::size_t>(end_row - start_row) * width);

    generate_mandelbrot_rows(
        width,
        height,
        max_iterations,
        x_min,
        x_max,
        y_min,
        y_max,
        start_row,
        end_row,
        results_part);

    // Umieszczenie fragmentu w odpowiednim miejscu obrazu.
    std::copy(
        results_part.begin(),
        results_part.end(),
        results_combined.begin() +
            static_cast<std::size_t>(start_row) * width);

    std::cout << "Obliczono fragment: ["
              << start_row << ", "
              << end_row << ")" << std::endl;
  }

  // Porównanie wyników.
  std::size_t differences = 0;

  for (std::size_t i = 0; i < results_full.size(); ++i)
  {
    if (results_full[i] != results_combined[i])
    {
      ++differences;
    }
  }

  std::cout << "\nLiczba pikseli: "
            << results_full.size() << std::endl;

  std::cout << "Liczba roznic: "
            << differences << std::endl;

  if (differences == 0)
  {
    std::cout << "TEST OK" << std::endl;
  }
  else
  {
    std::cout << "TEST FAILED" << std::endl;
  }

  return differences == 0 ? 0 : 1;
}