// SPDX-License-Identifier: MIT
// Shared checkerboard tile-mapping helpers for FSR 4.1.2 Lite checkerboard
// mode 3 (FSR411_REUSE_MODE=3): tiles are 16x16 cells of the half-res plane
// (= 64x64 output pixels); the active half of the board is selected by
// CHECKER_PARITY.
#ifndef CHECKER_TILE_HLSLI
#define CHECKER_TILE_HLSLI

#ifndef CHECKER_PARITY
#define CHECKER_PARITY 0
#endif

// Active tile column for checker tile column ck on tile row crow.
uint checker_tile_x(uint ck, uint crow)
{
    return (ck << 1) + (((uint)CHECKER_PARITY ^ (crow & 1u)) & 1u);
}

// True when output pixel (x, y) lies in an active (tiled) 64x64 tile.
bool checker_is_active_pixel(int x, int y)
{
    return ((((uint(x) >> 6) ^ (uint(y) >> 6)) & 1u) == (uint)CHECKER_PARITY);
}

#endif // CHECKER_TILE_HLSLI
