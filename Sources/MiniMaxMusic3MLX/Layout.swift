import MLX

func nclToNLC(_ x: MLXArray) -> MLXArray {
    x.transposed(0, 2, 1)
}

func nlcToNCL(_ x: MLXArray) -> MLXArray {
    x.transposed(0, 2, 1)
}
