#include "mandelbrot.h"
#include <omp.h>
#include <immintrin.h>
#include <cstddef>
#include <stdexcept>

/*
 * Zbiór Mandelbrota:
 * dla punktu c = c_real + i*c_imag iterujemy z(n+1) = z(n)^2 + c,
 * zaczynając od z(0) = 0.
 *
 * real_new = real^2 - imag^2 + c_real
 * imag_new = 2*real*imag + c_imag
 *
 * Punkt ucieka, gdy real^2 + imag^2 > 4.
 * Liczba iteracji do ucieczki wyznacza kolor punktu.
 * Brak ucieczki w zadanym limicie nie jest dowodem
 * przynależności punktu do zbioru.
 */

double pixel_to_x(
    int pixel_x,
    int width,
    double x_min,
    double x_max)
{
  double range = x_max - x_min;

  return x_min +
         (static_cast<double>(pixel_x) + 0.5) / width * range;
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

  if (is_main_cardioid_or_period2_bulb(c_real, c_imag))
  {
    return max_iterations;
  }

  for (int i = 0; i < max_iterations; ++i)
  {
    iterate(real, imag, c_real, c_imag);

    // Profilowanie pokazało, że (sesja Hotspots)
    // do warunku przypisano ok. 50% czasu CPU analizowanej funkcji,
    // co mogłoby wskazywać na problem z przewidywaniem skoków.

    // Odsetek błędnie przewidzianych skoków
    // (w sesji Investigate Branching)
    // dla próbek przypisanych do instrukcji jbe wyniósł ok. 0.57%.

    // Wynik nie daje podstaw do uznania błędnego przewidywania
    // skoków za główne wąskie gardło,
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

  bool test_cardioid =
      q * (q + x) <= 0.25 * c_imag * c_imag;

  bool test_period2_bulb =
      (c_real + 1) * (c_real + 1) +
          c_imag * c_imag <=
      0.0625;

  return test_cardioid || test_period2_bulb;
}

/*
 * Analiza asemblera w AMD uProf wykazała wykorzystanie
 * skalarnych instrukcji arytmetycznych.
 *
 * Raport wektoryzacji GCC (-fopt-info-vec-all) potwierdził
 * brak automatycznej wektoryzacji głównych pętli.
 *
 * Kompilator wskazał m.in.:
 * "unsupported control flow in loop".
 *
 * Ze względu na niezależność obliczeń poszczególnych
 * pikseli zastosowano ręczną wektoryzację SIMD.
 */

void calculate_pixels(
    int max_iterations,
    const __m256d &cr,
    const __m256d &ci,
    int *results)
{
  const __m256d zero = _mm256_setzero_pd();
  const __m256d two = _mm256_set1_pd(2.0);
  const __m256d four = _mm256_set1_pd(4.0);

  __m256d real = zero;
  __m256d imag = zero;

  // Wektorowy test kardioidy.
  __m256d x = _mm256_sub_pd(
      cr,
      _mm256_set1_pd(0.25));

  __m256d ci_squared = _mm256_mul_pd(ci, ci);

  __m256d q = _mm256_add_pd(
      _mm256_mul_pd(x, x),
      ci_squared);

  __m256d test_cardioid = _mm256_cmp_pd(
      _mm256_mul_pd(q, _mm256_add_pd(q, x)),
      _mm256_mul_pd(_mm256_set1_pd(0.25), ci_squared),
      _CMP_LE_OQ);

  // Wektorowy test bulwy okresu drugiego.
  __m256d bulb_x = _mm256_add_pd(
      cr,
      _mm256_set1_pd(1.0));

  __m256d test_period2_bulb = _mm256_cmp_pd(
      _mm256_add_pd(
          _mm256_mul_pd(bulb_x, bulb_x),
          ci_squared),
      _mm256_set1_pd(0.0625),
      _CMP_LE_OQ);

  // Punkty należące do kardioidy lub bulwy.
  __m256d inside = _mm256_or_pd(
      test_cardioid,
      test_period2_bulb);

  // Początkowo wszystkie punkty są aktywne.
  __m256d active = _mm256_cmp_pd(
      zero,
      zero,
      _CMP_EQ_OQ);

  // Wyłączenie punktów należących do kardioidy lub bulwy.
  active = _mm256_andnot_pd(inside, active);

  // Domyślna wartość wyniku dla każdego punktu.
  for (int j = 0; j < 4; ++j)
  {
    results[j] = max_iterations;
  }

  // Wszystkie punkty należą do kardioidy lub bulwy.
  if (_mm256_movemask_pd(active) == 0)
  {
    return;
  }

  for (int i = 0; i < max_iterations; ++i)
  {
    __m256d real_squared = _mm256_mul_pd(real, real);
    __m256d imag_squared = _mm256_mul_pd(imag, imag);

    __m256d new_real = _mm256_add_pd(
        _mm256_sub_pd(real_squared, imag_squared),
        cr);

    __m256d new_imag = _mm256_add_pd(
        _mm256_mul_pd(
            _mm256_mul_pd(two, real),
            imag),
        ci);

    real = new_real;
    imag = new_imag;

    __m256d magnitude_squared = _mm256_add_pd(
        _mm256_mul_pd(real, real),
        _mm256_mul_pd(imag, imag));

    // Punkty spełniające warunek ucieczki.
    __m256d escaped = _mm256_cmp_pd(
        magnitude_squared,
        four,
        _CMP_GT_OQ);

    // Punkty, które uciekły po raz pierwszy
    // w aktualnej iteracji.
    __m256d newly_escaped = _mm256_and_pd(
        active,
        escaped);

    int escaped_mask = _mm256_movemask_pd(newly_escaped);

    // Zapis liczby iteracji dla punktów,
    // które właśnie uciekły.
    if (escaped_mask != 0)
    {
      for (int j = 0; j < 4; ++j)
      {
        if (escaped_mask & (1 << j))
        {
          results[j] = i + 1;
        }
      }
    }

    // Aktualizacja maski aktywności.
    active = _mm256_andnot_pd(escaped, active);

    // Zakończenie, jeśli nie pozostał żaden aktywny punkt.
    if (_mm256_movemask_pd(active) == 0)
    {
      break;
    }

    // Zerowanie wartości nieaktywnych punktów,
    // aby ograniczyć powstawanie przepełnień i NaN.
    real = _mm256_and_pd(real, active);
    imag = _mm256_and_pd(imag, active);
  }
}

// Obliczanie pojedynczego wiersza obrazu.
static void calculate_row(
    int pixel_y,
    int width,
    int height,
    int max_iterations,
    double x_min,
    double x_max,
    double y_min,
    double y_max,
    int *results)
{
  double c_imag = pixel_to_y(
      pixel_y, height, y_min, y_max);

  // Wszystkie cztery piksele znajdują się w tym samym wierszu.
  __m256d ci = _mm256_set1_pd(c_imag);

  int pixel_x = 0;

  // Obliczanie pełnych grup po cztery piksele.
  for (; pixel_x + 3 < width; pixel_x += 4)
  {
    __m256d cr = _mm256_set_pd(
        pixel_to_x(pixel_x + 3, width, x_min, x_max),
        pixel_to_x(pixel_x + 2, width, x_min, x_max),
        pixel_to_x(pixel_x + 1, width, x_min, x_max),
        pixel_to_x(pixel_x, width, x_min, x_max));

    calculate_pixels(
        max_iterations,
        cr,
        ci,
        results + pixel_x);
  }

  // Skalarna obsługa pozostałych pikseli,
  // jeśli szerokość obrazu nie jest podzielna przez 4.
  for (; pixel_x < width; ++pixel_x)
  {
    double c_real = pixel_to_x(
        pixel_x, width, x_min, x_max);

    results[pixel_x] = calculate_pixel(
        max_iterations,
        c_real,
        c_imag);
  }
}

// Obliczanie przydzielonego zakresu wierszy obrazu.
// start_row - pierwszy wiersz (wlacznie).
// end_row - koniec zakresu (wylacznie).
// width i height oznaczaja wymiary calego obrazu.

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
    std::vector<int> &results)
{
  // Walidacja parametrow wejsciowych.
  if (width <= 0 ||
      height <= 0 ||
      max_iterations <= 0 ||
      !(x_min < x_max) ||
      !(y_min < y_max) ||
      start_row < 0 ||
      end_row > height ||
      start_row > end_row)
  {
    throw std::invalid_argument("Invalid Mandelbrot parameters");
  }

  std::size_t required_size =
      static_cast<std::size_t>(end_row - start_row) * width;

  if (results.size() != required_size)
  {
    throw std::invalid_argument("Invalid results buffer size");
  }

#pragma omp parallel for schedule(dynamic)
  for (int pixel_y = start_row; pixel_y < end_row; ++pixel_y)
  {
    int local_row = pixel_y - start_row;

    std::size_t row_offset =
        static_cast<std::size_t>(local_row) * width;

    calculate_row(
        pixel_y,
        width,
        height,
        max_iterations,
        x_min,
        x_max,
        y_min,
        y_max,
        results.data() + row_offset);
  }
}