def _read_u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little")


def _read_u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def _read_i32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little", signed=True)


def read_bmp(path: str) -> tuple[int, int, list[list[list[int]]]]:
    with open(path, "rb") as file:
        data = file.read()

    if len(data) < 54 or data[:2] != b"BM":
        raise ValueError("The input file is not a BMP image")
    if _read_u32(data, 14) < 40:
        raise ValueError("Only BMP files with BITMAPINFOHEADER are supported")

    pixel_offset = _read_u32(data, 10)
    width = _read_i32(data, 18)
    height = _read_i32(data, 22)
    planes = _read_u16(data, 26)
    bits_per_pixel = _read_u16(data, 28)
    compression = _read_u32(data, 30)

    if width <= 0 or height == 0:
        raise ValueError("BMP dimensions must be positive")
    if planes != 1 or bits_per_pixel != 24 or compression != 0:
        raise ValueError("Only uncompressed 24-bit BMP images are supported")

    absolute_height = height if height > 0 else -height
    row_size = ((width * 3) + 3) // 4 * 4
    required_size = pixel_offset + row_size * absolute_height
    if len(data) < required_size:
        raise ValueError("BMP pixel data is truncated")

    rows = []
    for row_index in range(absolute_height):
        source_row = absolute_height - 1 - row_index if height > 0 else row_index
        row_start = pixel_offset + source_row * row_size
        row = []
        for column in range(width):
            pixel_start = row_start + column * 3
            blue = data[pixel_start]
            green = data[pixel_start + 1]
            red = data[pixel_start + 2]
            row.append([red, green, blue])
        rows.append(row)

    return width, absolute_height, rows


def _append_u16(data: bytearray, value: int) -> None:
    data.extend(value.to_bytes(2, "little", signed=False))


def _append_u32(data: bytearray, value: int) -> None:
    data.extend(value.to_bytes(4, "little", signed=False))


def _append_i32(data: bytearray, value: int) -> None:
    data.extend(value.to_bytes(4, "little", signed=True))


def write_bmp(path: str, pixels: list[list[list[int]]]) -> None:
    if not pixels or not pixels[0]:
        raise ValueError("Cannot write an empty image")
    width = len(pixels[0])
    height = len(pixels)
    if any(len(row) != width for row in pixels):
        raise ValueError("Image rows must have the same length")

    row_size = ((width * 3) + 3) // 4 * 4
    padding_size = row_size - width * 3
    pixel_data_size = row_size * height
    file_size = 14 + 40 + pixel_data_size
    data = bytearray()

    data.extend(b"BM")
    _append_u32(data, file_size)
    _append_u32(data, 0)
    _append_u32(data, 54)
    _append_u32(data, 40)
    _append_i32(data, width)
    _append_i32(data, height)
    _append_u16(data, 1)
    _append_u16(data, 24)
    _append_u32(data, 0)
    _append_u32(data, pixel_data_size)
    _append_i32(data, 2835)
    _append_i32(data, 2835)
    _append_u32(data, 0)
    _append_u32(data, 0)

    for row in reversed(pixels):
        for pixel in row:
            red = max(0, min(255, int(pixel[0])))
            green = max(0, min(255, int(pixel[1])))
            blue = max(0, min(255, int(pixel[2])))
            data.extend((blue, green, red))
        data.extend(b"\x00" * padding_size)

    with open(path, "wb") as file:
        file.write(data)
