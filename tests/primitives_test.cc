#include "test_utils.h"
#include "ctranslate2/primitives.h"
#include "dispatch.h"

class PrimitiveTest : public ::testing::TestWithParam<Device> {
};

TEST_P(PrimitiveTest, StridedFill) {
  const Device device = GetParam();
  StorageView x({3, 2}, float(0), device);
  StorageView expected({3, 2}, std::vector<float>{1, 0, 1, 0, 1, 0}, device);
  DEVICE_DISPATCH(device, primitives<D>::strided_fill(x.data<float>(), 1.f, 2, 3));
  expect_storage_eq(x, expected);
}

TEST_P(PrimitiveTest, IndexedFill) {
  const Device device = GetParam();
  StorageView x({6}, float(0), device);
  StorageView ids({3}, std::vector<int32_t>{0, 2, 5}, device);
  StorageView expected({6}, std::vector<float>{1, 0, 1, 0, 0, 1}, device);
  DEVICE_DISPATCH(device, primitives<D>::indexed_fill(x.data<float>(), 1.f, ids.data<int32_t>(), 3));
  expect_storage_eq(x, expected);
}

TEST_P(PrimitiveTest, LogSumExp) {
  const Device device = GetParam();
  StorageView x({8}, std::vector<float>{0.6, 0.2, -1.2, 0.1, 0.3, 0.5, -1.3, 0.2}, device);
  float result = 0;
  DEVICE_DISPATCH(device, result = primitives<D>::logsumexp(x.data<float>(), x.size()));
  EXPECT_NEAR(result, 2.1908040046691895, 1e-6);
}

TEST_P(PrimitiveTest, PenalizePreviousTokens) {
  const Device device = GetParam();
  const float penalty = 1.2f;
  StorageView scores({2, 4}, std::vector<float>{0.6, 0.2, -1.2, 0.1, 0.3, 0.5, -1.3, 0.2});
  StorageView previous_ids({2, 2}, std::vector<int32_t>{2, 2, 1, 2}, device);
  StorageView previous_scores({2, 2}, std::vector<float>{-1.2, -1.2, 0.5, -1.3}, device);
  StorageView expected = scores;
  expected.at<float>({0, 2}) *= penalty;
  expected.at<float>({1, 1}) /= penalty;
  expected.at<float>({1, 2}) *= penalty;
  scores = scores.to(device);
  DEVICE_DISPATCH(device, primitives<D>::penalize_previous_tokens(scores.data<float>(),
                                                                  previous_scores.data<float>(),
                                                                  previous_ids.data<int32_t>(),
                                                                  penalty,
                                                                  scores.dim(0),
                                                                  previous_ids.dim(1),
                                                                  scores.dim(1)));
  expect_storage_eq(scores, expected);
}

INSTANTIATE_TEST_SUITE_P(CPU, PrimitiveTest, ::testing::Values(Device::CPU));
#ifdef CT2_WITH_CUDA
INSTANTIATE_TEST_SUITE_P(CUDA, PrimitiveTest, ::testing::Values(Device::CUDA));
#endif

#ifdef CT2_USE_HIP
#include "env.h"

TEST(HipAttentionTest, BatchedGemvAndFallbacks) {
  if (get_device_count(Device::CUDA) == 0)
    GTEST_SKIP() << "HIP GPU required";
  if (read_bool_from_env("CT2_CUDA_TRUE_FP16_GEMM", true))
    GTEST_SKIP() << "FP32 reference requires CT2_CUDA_TRUE_FP16_GEMM=0";
  // Run fresh processes for all query/key and experimental value flag combinations.
  // Dyadic inputs keep the FP32 reduction exact; reference indexing is row-major.
  auto check = [](bool tb, dim_t length, dim_t rows, dim_t batch,
                  dim_t padding, bool broadcast, bool ta, float alpha, float beta) {
    const dim_t n = tb ? length : 64, k = tb ? 64 : length;
    const dim_t lda = (ta ? rows : k) + padding;
    const dim_t ldb = (tb ? k : n) + padding, ldc = n + padding;
    const dim_t sa = (ta ? k : rows) * lda;
    const dim_t sb = (tb ? n : k) * ldb, sc = rows * ldc;
    std::vector<float16_t> av(batch * sa), bv(batch * sb), cv(batch * sc);
    for (dim_t i = 0; i < dim_t(av.size()); ++i)
      av[i] = float16_t((int(i % 17) - 8) / 16.f);
    for (dim_t i = 0; i < dim_t(bv.size()); ++i)
      bv[i] = float16_t((int(i % 19) - 9) / 16.f);
    for (dim_t i = 0; i < dim_t(cv.size()); ++i)
      cv[i] = float16_t((int(i % 7) - 3) / 8.f);
    StorageView a({batch * sa}, av, Device::CUDA);
    StorageView b({batch * sb}, bv, Device::CUDA);
    StorageView c({batch * sc}, cv, Device::CUDA);
    primitives<Device::CUDA>::gemm_batch_strided(
      ta, tb, rows, n, k, alpha, a.data<float16_t>(), lda, sa,
      b.data<float16_t>(), ldb, broadcast ? 0 : sb,
      beta, c.data<float16_t>(), ldc, sc, batch);
    const auto cpu = c.to(Device::CPU);
    SCOPED_TRACE(::testing::Message() << "tb=" << tb << " length=" << length
                 << " rows=" << rows << " batch=" << batch << " pad=" << padding
                 << " broadcast=" << broadcast << " ta=" << ta
                 << " alpha=" << alpha << " beta=" << beta);
    for (dim_t z = 0; z < batch; ++z) for (dim_t row = 0; row < rows; ++row) {
      for (dim_t col = 0; col < n; ++col) {
        double sum = 0;
        for (dim_t j = 0; j < k; ++j) {
          const auto ai = z * sa + (ta ? j * lda + row : row * lda + j);
          const auto bi = (broadcast ? 0 : z * sb) + (tb ? col * ldb + j : j * ldb + col);
          sum += double(float(av[ai])) * float(bv[bi]);
        }
        const auto ci = z * sc + row * ldc + col;
        ASSERT_EQ(cpu.data<float16_t>()[ci], float16_t(float(alpha * sum + beta * float(cv[ci]))));
      }
      for (dim_t col = n; col < ldc; ++col) {
        const auto ci = z * sc + row * ldc + col;
        ASSERT_EQ(cpu.data<float16_t>()[ci], cv[ci]);  // Padding remains untouched.
      }
    }
  };
  for (bool tb : {false, true}) {
    const float alpha = tb ? .125f : 1.f;
    for (dim_t length : {1, 7, 64, 127, 448, 449, 1499, 1500, 1501})
      check(tb, length, 1, 16, 0, false, false, alpha, 0.f);
    for (dim_t length : {127, 1500}) {
      check(tb, length, 2, 16, 0, false, false, alpha, 0.f);
      check(tb, length, 1, 2, 0, false, false, alpha, 0.f);
      check(tb, length, 1, 16, 3, false, false, alpha, 0.f);
      check(tb, length, 1, 16, 0, true, false, alpha, 0.f);
      check(tb, length, 1, 16, 0, false, true, alpha, 0.f);
      check(tb, length, 1, 16, 0, false, false, -.5f, 0.f);
      check(tb, length, 1, 16, 0, false, false, alpha, .5f);
    }
  }
}
#endif
