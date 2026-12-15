[Research tree](../README.md) / Look up BF16 products / Matrix multiplication and attention

# Can a 32 KiB table replace a multiply?

The table fits. The lookup still costs time. In the tested shapes it lost to direct multiply-add on both CUDA and a single CPU thread.

## The idea

A BF16 word already encodes a sign, an eight-bit exponent and a seven-bit fraction. Replacing that word by an index into all 65,536 possible bit patterns still requires 16 bits. A full two-input table has 2³² entries. Storing a BF16 result would take 8 GiB for just one binary operation and could round before accumulation.

Instead, extract the two seven-bit fractions and look up only their product. For normal inputs, the implicit leading one gives integer significands `128 + i` and `128 + j`. Their product fits in 16 bits. A **128 × 128 × 2 byte** lookup table uses 32 KiB. The code folds the normalization carry into the stored word.

```text
fraction_pair = ((x & 127) << 7) | (y & 127)
product_bits  = table[fraction_pair]
product       = combine_sign_exponent_and_fraction(x, y, product_bits)
accumulator   = fp32_add(accumulator, product)
```

This sketch omits zero handling. The implementation targets zero and the checked finite input range. It does not cover all subnormals, infinities, NaNs or exponent overflow. The operand arrays are unchanged, so the table adds 32 KiB to the working set.

## Experiments

The direct path uses the same layout and reduction order as its lookup counterpart. This isolates the cost of replacing an arithmetic instruction. The CUDA comparison uses a custom FMA control. The separate dictionary experiments use cuBLAS. Mixing these controls would give a misleading speedup.

| Operation | CUDA, RTX 3090 | CPU, one i7-1165G7 thread |
| --- | ---: | ---: |
| Matrix multiply | 0.508–0.703× | 0.057–0.175× |
| Dense decode | 0.527–0.670× | 0.058–0.169× |
| Causal prefill | 0.532–0.586× | Unmeasured |

The control and candidate FP32 results matched bit for bit on the tested inputs. No crossover appeared across the 40 GPU and 24 CPU cases. A table read still depends on loading both operands and extracting their fields. Sign and exponent reconstruction, zero handling and accumulation remain. A cache hit can reduce the cost of the read without removing these dependencies.

[CUDA kernel](../benchmarks/cross_gpu/arith.cu) · [Device multiply helper](../benchmarks/cross_gpu/split.cu) · [CPU implementation](../benchmarks/cross_cpu/mant.cpp) · [Measurements](../results/operators.csv)

A separate [dictionary experiment](projection.md) uses indices to reduce transferred bytes while keeping the arithmetic. That changes the limiting resource.
