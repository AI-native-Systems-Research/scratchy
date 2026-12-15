// SPDX-License-Identifier: Apache-2.0
//
// The column tile Splash's af4g64 image is laid out in, and the threadgroup of every decode tile
// over it (`affine_staged`, `affine_register`): GGUF_TILE_COLUMNS (metal/abi/Gguf.h).

#pragma once

constant constexpr uint kTileColumns = 64;
