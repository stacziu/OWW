
#include <iostream>
#include <immintrin.h>

int main()
{
  // Tworzymy dwa wektory po cztery liczby.
  __m256d a = _mm256_set_pd(4.0, 3.0, 2.0, 1.0);
  __m256d b = _mm256_set_pd(40.0, 30.0, 20.0, 10.0);

  // Mnożymy cztery pary liczb jednocześnie.
  __m256d result = _mm256_mul_pd(a, b);

  // Zapisujemy wynik do zwykłej tablicy.
  double output[4];
  _mm256_storeu_pd(output, result);

  // Wyświetlamy wyniki.
  for (int i = 0; i < 4; ++i)
  {
    std::cout << output[i] << std::endl;
  }

  return 0;
}
