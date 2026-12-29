// Bytes 0 through 15 encode the GGUF IQ4_NL/IQ4_XS signed codebook.
// -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.
const uvec4 IQ4_CODEBOOK = uvec4(
    0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);

uint iq4_codebook_byte(uint code) {
    return (IQ4_CODEBOOK[code >> 2u] >> ((code & 3u) * 8u)) & 255u;
}

int iq4_codebook_value(uint code) {
    return bitfieldExtract(int(iq4_codebook_byte(code)), 0, 8);
}
