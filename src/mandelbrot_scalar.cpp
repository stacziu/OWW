#include "mandelbrot_scalar.h"
#include <omp.h>
#include <immintrin.h>

/*
 * Zbiór Mandelbrota:
 * dla punktu c = c_real + i*c_imag iterujemy z(n+1) = z(n)^2 + c,
 * zaczynając od z(0) = 0. Po rozdzieleniu na części rzeczywistą i urojoną:
 * real_new = real^2 - imag^2 + c_real
 * imag_new = 2*real*imag + c_imag
 *
 * Punkt ucieka, gdy sqrt(real^2 + imag^2) > 2, czyli po sprawdzeniu
 * real^2 + imag^2 > 4. Liczba iteracji do ucieczki wyznacza kolor punktu;
 * punkty pozostające wewnątrz przez max_iterations należą do zbioru.
 *
 * Współrzędne piksela są odwzorowywane liniowo na prostokąt zespolony
 * [x_min, x_max] x [y_min, y_max]. Punkty kardyioidy i okresu-2 bańki
 * są przyspieszone: uznaje się je za należące do zbioru bez pełnej iteracji.
 * Zbiór jest symetryczny względem osi rzeczywistej, dlatego oblicza się
 * osobno tylko górną połowę obrazu i kopiuje wynik do dolnej połowy.
 * Obliczenia wierszy wykonuje OpenMP z dynamicznym podziałem zadań.
 */
namespace scalar
{
  double pixel_to_x(
      int pixel_x,
      int width,
      double x_min,
      double x_max)
  {
    double range = x_max - x_min;
    return x_min + (static_cast<double>(pixel_x) + 0.5) / width * (range); // zamiast początku piksela to jego środek
  }

  double pixel_to_y(
      int pixel_y,
      int height,
      double y_min,
      double y_max)
  {
    double center = (y_min + y_max) / 2.0;
    double half_range = (y_max - y_min) / 2.0;

    double distance_from_center =
        (height / 2.0 - (pixel_y + 0.5)) *
        (2.0 * half_range / height);

    return center - distance_from_center;
  }

  void iterate(
      double &real,
      double &imag,
      double c_real,
      double c_imag)
  {
    double new_real = real * real - imag * imag + c_real;
    double new_imag = 2 * real * imag + c_imag;

    real = new_real;
    imag = new_imag;
  }

  bool is_escaped(
      double real,
      double imag)
  {
    return (real * real + imag * imag) > 4.0;
  }

  int calculate_pixel(
      int max_iterations,
      double c_real,
      double c_imag)
  {
    double real = 0.0;
    double imag = 0.0;
    // zwracanie max_iterations dla punktów w głównym sercu lub okresie 2 bańki
    if (is_main_cardioid_or_period2_bulb(c_real, c_imag))
    {
      return max_iterations;
    }

    for (int i = 0; i < max_iterations; ++i)
    {
      iterate(real, imag, c_real, c_imag);

      // profilowanie pokazało że (sesja hotspots)
      // do warunku przypisano ok. 50% czasu CPU analizowanej funkcji
      // co mogłoby wskazywać na problem z przewidywaniem skoków.

      // odsetek blednie przewidzianych skokow (w sesji investigate branching)
      // dla probek przypisanych do instrukcji jbe wyniosl ok. 0.57%.

      // wynik nie daje podstaw do uznania blednego przewidywania
      // skokow za glowne waskie gardlo,
      // dlatego pozostawiono warunek bez zmian.
      if (is_escaped(real, imag))
      {
        return i + 1;
      }
    }
    return max_iterations;
  }

  bool is_main_cardioid_or_period2_bulb(
      double c_real,
      double c_imag)
  {
    double x = c_real - 0.25;
    double q = x * x + c_imag * c_imag;

    bool test_cardioid = q * (q + x) <= 0.25 * c_imag * c_imag;
    bool test_period2_bulb = (c_real + 1) * (c_real + 1) + c_imag * c_imag <= 0.0625;

    return test_cardioid || test_period2_bulb;
  }

  void generate_mandelbrot_set(
      int width,
      int height,
      int max_iterations,
      double x_min,
      double x_max,
      double y_min,
      double y_max,
      std::vector<int> &results)
  {
#pragma omp parallel for schedule(dynamic)
    for (int pixel_y = 0; pixel_y < height / 2; ++pixel_y)
    {
      for (int pixel_x = 0; pixel_x < width; ++pixel_x)
      {
        double c_real = pixel_to_x(pixel_x, width, x_min, x_max);
        double c_imag = pixel_to_y(pixel_y, height, y_min, y_max);

        int pixel_value = calculate_pixel(max_iterations, c_real, c_imag);
        results[pixel_y * width + pixel_x] = pixel_value;

        int mirrored_pixel_y = height - pixel_y - 1;
        results[mirrored_pixel_y * width + pixel_x] = pixel_value;
      }
    }
    // Przy nieparzystej wysokości obliczamy środkowy wiersz osobno.
    if (height % 2 != 0)
    {
      int pixel_y = height / 2;

#pragma omp parallel for schedule(dynamic)
      for (int pixel_x = 0; pixel_x < width; ++pixel_x)
      {
        double c_real = pixel_to_x(pixel_x, width, x_min, x_max);
        double c_imag = pixel_to_y(pixel_y, height, y_min, y_max);

        results[pixel_y * width + pixel_x] = calculate_pixel(max_iterations, c_real, c_imag);
      }
    }
  }

  void generate_mandelbrot_set_no_symmetry(
      int width,
      int height,
      int max_iterations,
      double x_min,
      double x_max,
      double y_min,
      double y_max,
      std::vector<int> &results)
  {
#pragma omp parallel for schedule(dynamic)
    for (int pixel_y = 0; pixel_y < height; ++pixel_y)
    {
      double c_imag = pixel_to_y(
          pixel_y, height, y_min, y_max);

      for (int pixel_x = 0; pixel_x < width; ++pixel_x)
      {
        double c_real = pixel_to_x(
            pixel_x, width, x_min, x_max);

        results[pixel_y * width + pixel_x] =
            calculate_pixel(
                max_iterations,
                c_real,
                c_imag);
      }
    }
  }
}