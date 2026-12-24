namespace fitq_test {

struct OfficialVector {
    const char* code;
    int ring;
    bool has_w;
    uint32_t unit_bits;
    uint16_t srow_bits;
    uint32_t sum;
    uint32_t check;
    std::vector<uint32_t> words;
    std::vector<uint8_t> q;
    uint32_t w_bits[8];
};

static inline float u32_to_f32(uint32_t b) {
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

static inline void append_u32_le(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static inline void append_u64_le(std::vector<uint8_t>& dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

static inline std::vector<uint8_t> build_synthetic_fitq_bytes(
    const std::map<std::string, std::map<std::string, std::vector<uint8_t>>>& tensor_parts,
    const std::map<std::string, std::string>& tensor_record_bodies_without_parts,
    const std::string& extra_meta_kv = "") {
    std::vector<uint8_t> payload;
    std::map<std::string, std::map<std::string, std::pair<uint64_t, uint64_t>>> part_offsets;
    std::map<std::string, std::string> tensor_hashes;

    for (const auto& tkv : tensor_parts) {
        const std::string& tname = tkv.first;
        std::vector<uint8_t> concat;
        for (const auto& pkv : tkv.second) {
            const std::string& pname = pkv.first;
            const auto& bytes = pkv.second;
            while ((payload.size() & 63u) != 0u) payload.push_back(0u);
            uint64_t off = static_cast<uint64_t>(payload.size());
            payload.insert(payload.end(), bytes.begin(), bytes.end());
            part_offsets[tname][pname] = {off, static_cast<uint64_t>(bytes.size())};
            concat.insert(concat.end(), bytes.begin(), bytes.end());
        }
        tensor_hashes[tname] = ink::FitqFile::sha256_hex(concat.data(), concat.size());
    }

    std::string tensor_sha_json = "{";
    bool first = true;
    for (const auto& kv : tensor_hashes) {
        if (!first) tensor_sha_json += ",";
        first = false;
        tensor_sha_json += json::escape_str(kv.first) + ":" + json::escape_str(kv.second);
    }
    tensor_sha_json += "}";

    std::string tensors_json = "{";
    first = true;
    for (const auto& tkv : tensor_parts) {
        if (!first) tensors_json += ",";
        first = false;
        const std::string& tname = tkv.first;
        std::string parts_json = "{";
        bool pfirst = true;
        for (const auto& pkv : part_offsets[tname]) {
            if (!pfirst) parts_json += ",";
            pfirst = false;
            parts_json += json::escape_str(pkv.first) + ":[" +
                          std::to_string(pkv.second.first) + "," +
                          std::to_string(pkv.second.second) + "]";
        }
        parts_json += "}";
        const std::string& body = tensor_record_bodies_without_parts.at(tname);
        tensors_json += json::escape_str(tname) + ":{" + body + ",\"parts\":" + parts_json + "}";
    }
    tensors_json += "}";

    const std::string weights_input = "{\"tensor_sha256\":" + tensor_sha_json + ",\"tensors\":" + tensors_json + "}";
    const std::string weights_sha = ink::FitqFile::sha256_hex(weights_input.data(), weights_input.size());
    const std::string zeros64(64, '0');

    std::string meta_json = "{";
    if (!extra_meta_kv.empty()) meta_json += extra_meta_kv + ",";
    meta_json += "\"names\":{\"embedding\":\"embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"layers.\"},";
    meta_json += "\"signature\":\"" + zeros64 + "\",";
    meta_json += "\"snapshot\":\"1.0\",";
    meta_json += "\"tensor_sha256\":" + tensor_sha_json + ",";
    meta_json += "\"weights_sha256\":\"" + weights_sha + "\"}";

    std::string hdr_placeholder =
        "{\"format\":\"FITQ\",\"meta\":" + meta_json + ",\"tensors\":" + tensors_json + ",\"version\":1}";
    const std::string sig = ink::FitqFile::sha256_hex(hdr_placeholder.data(), hdr_placeholder.size());
    const size_t pos = hdr_placeholder.find("\"signature\":\"" + zeros64 + "\"");
    std::string hdr_json = hdr_placeholder;
    hdr_json.replace(pos + 13, 64, sig);

    size_t padded_total = (16u + hdr_json.size() + 63u) & ~size_t(63u);
    size_t hdr_len = padded_total - 16u;
    std::string hdr_padded = hdr_json + std::string(hdr_len - hdr_json.size(), ' ');

    std::vector<uint8_t> out;
    out.reserve(padded_total + payload.size());
    out.push_back('F');
    out.push_back('I');
    out.push_back('T');
    out.push_back('Q');
    append_u32_le(out, 1u);
    append_u64_le(out, static_cast<uint64_t>(hdr_len));
    out.insert(out.end(), hdr_padded.begin(), hdr_padded.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

static inline void write_file_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to write test file: " + p.string());
    if (!bytes.empty()) f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    f.close();
}

}

static void test_fitq_19_official_conformance_vectors() {
    using namespace fitq_test;
    const std::vector<OfficialVector> vecs = {
        {"t2",256,true,0x3C99E99Bu,0x3555u,32953u,0x0043D88Eu,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u},{18,167,117,147,24,207,108,84,92,96,125,129,82,183,223,66,54,76,73,41,142,204,104,135,168,135,16,89,222,27,166,134,120,120,85,160,32,40,111,57,120,105,44,59,184,162,184,105,174,0,65,115,102,133,77,121,176,99,91,170,56,9,66,40},{0xBF2DADD8u,0x3E824B99u,0xBD6FEDC0u,0x3E045C8Cu,0xBF240FD8u,0x3F014321u,0xBDEB5EDDu,0xBE87C7B6u}},
        {"t2p5",256,true,0x3CA84241u,0x3555u,31815u,0x003F11F1u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u},{148,86,115,106,90,81,219,165,106,71,83,228,130,106,159,126,120,112,72,65,108,16,148,83,84,174,128,106,32,195,98,79,170,143,121,73,72,104,148,220,112,229,148,222,128,116,104,124,206,62,121,104,54,80,63,122,66,0,246,183,104,105,100,44},{0x3E17B545u,0xBE8D6D5Du,0xBD9F2EBEu,0xBE0EAC46u,0xBE7ED16Fu,0xBE9EF32Bu,0x3F22568Au,0x3E876E60u}},
        {"t2p5",160,false,0x00000000u,0x0000u,20388u,0x00199276u,{0xF41BFF65u,0xF514495Eu,0xFBC95F61u,0xD487F913u,0x5F1414E1u,0x6C831E85u,0xE5249CACu,0xA095D974u,0x6CD1C189u,0xC8F9B4D9u,0x323F96E8u,0xDCBC25B9u,0x596E0000u},{48,91,215,128,182,173,77,129,26,220,116,159,98,81,159,51,222,171,126,67,106,127,127,9,196,120,94,152,106,164,175,126,142,120,135,54,114,98,126,135,98,97,63,133,90,229,123,158,62,78,133,89,130,81,65,165,202,106,81,142,162,66,185,140},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t2p5",32,false,0x00000000u,0x0000u,3584u,0x0000DE96u,{0x87985AA5u,0x155B24A3u,0x48200000u},{148,166,115,121,90,81,155,79,106,71,83,228,130,106,159,126,120,112,72,65,108,16,148,83,84,174,128,106,32,195,98,79},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t3",256,true,0x3CAB35F1u,0x3555u,33981u,0x0040FF36u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u},{246,172,230,149,124,140,148,104,18,62,26,238,182,120,57,90,204,109,185,117,72,174,144,199,214,54,122,117,184,162,184,105,162,150,128,88,112,183,35,139,206,122,24,166,84,183,206,126,72,211,110,115,58,118,135,102,148,156,155,117,90,60,165,180},{0x3F5553CDu,0x3EA2C4EEu,0x3F38CC96u,0x3E21806Du,0xBC8664F3u,0x3DC2A06Bu,0x3E1A5E9Fu,0xBE1F70A7u}},
        {"t3",160,false,0x00000000u,0x0000u,20040u,0x0018BCCDu,{0xECDB3505u,0xC501D738u,0x0333B1ABu,0xD5DB8E28u,0x27C558C7u,0x17622B89u,0x10777280u,0x3AC6BFF3u,0x4A2D848Fu,0xAD3F23F1u,0x6165CD71u,0xC1BBA394u,0x0CE65770u,0x070EBAF4u,0xDA5A095Cu},{62,137,138,56,138,92,110,153,96,71,164,148,194,205,96,97,138,122,145,156,54,18,177,221,126,189,104,203,198,156,68,183,174,154,120,161,116,99,114,50,132,107,96,72,114,36,51,71,88,126,187,141,142,144,220,159,36,191,81,41,170,93,79,43},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t3",32,false,0x00000000u,0x0000u,4353u,0x00011CC9u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u},{246,124,135,107,124,140,148,190,18,62,26,238,182,120,57,90,204,109,185,117,72,174,144,199,214,54,122,117,184,162,184,105},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t3p5",256,true,0x3E14F4B8u,0x3555u,5395u,0x000A6906u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u,0xF4B8B651u,0xAC2E0A68u,0xC104A7F9u},{6,14,24,21,13,13,39,31,21,26,26,18,26,27,29,20,19,25,33,13,21,31,15,29,20,23,26,20,8,20,21,25,29,17,21,28,26,39,20,27,21,17,13,9,33,21,13,19,21,17,24,20,24,31,24,27,16,15,25,27,28,22,22,16},{0xBF3A2642u,0xBEADBD4Fu,0x3E14EB69u,0x00000000u,0xBEC68F36u,0xBEC68F36u,0x3F5F611Du,0x3EF83304u}},
        {"t3p5",160,false,0x00000000u,0x0000u,3394u,0x00042672u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5180000u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du},{18,27,15,23,17,9,14,2,21,26,34,17,26,27,25,20,19,29,33,17,17,31,11,33,20,15,30,20,8,12,25,25,21,13,25,32,30,39,28,23,33,29,25,17,33,9,9,15,17,17,28,20,24,23,28,35,20,15,21,15,36,14,10,8},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t3p5",32,false,0x00000000u,0x0000u,633u,0x00002C29u,{0x87985AA5u,0x155B0000u,0x4820F4C4u,0x81B3AC98u},{10,14,5,20,17,14,4,33,13,30,12,10,30,35,21,12,15,17,41,13,25,35,11,25,20,23,30,8,16,16,25,33},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t4",256,true,0x3DF62ACFu,0x3555u,7444u,0x000E8E63u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u,0xF4B8B651u,0xAC2E0A68u,0xC104A7F9u,0xEA8E0D84u,0x4CED9B7Bu,0x0FD213FAu,0xF803D0ACu},{32,31,20,36,16,31,45,43,21,28,22,14,34,26,31,39,36,29,31,33,37,17,30,40,17,39,31,23,26,39,26,25,25,39,42,34,14,12,24,22,22,26,25,23,48,36,36,47,17,25,20,27,18,30,11,20,31,52,29,33,36,39,31,13},{0x3E0F8FFFu,0x3DCD16DAu,0xBEAE536Du,0x3E99D124u,0xBF002E49u,0x3DCD16DAu,0x3F2932DAu,0x3F14B092u}},
        {"t4",160,false,0x00000000u,0x0000u,4656u,0x0005B47Du,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u},{24,19,34,17,24,39,41,35,29,40,34,30,38,22,31,31,32,21,35,33,33,21,34,40,25,39,27,15,30,31,18,17,21,27,42,22,6,16,36,30,30,34,37,27,44,32,32,47,21,25,24,31,18,30,11,24,31,48,37,45,28,39,23,9},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t4",32,false,0x00000000u,0x0000u,879u,0x000039F6u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u},{24,12,13,37,20,31,35,26,17,40,30,21,38,34,23,31,32,17,35,29,33,29,22,28,17,39,39,15,26,39,26,21},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t5",256,true,0x3D073D59u,0x3555u,29464u,0x00395CEAu,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u,0xF4B8B651u,0xAC2E0A68u,0xC104A7F9u,0xEA8E0D84u,0x4CED9B7Bu,0x0FD213FAu,0xF803D0ACu,0xC0D42547u,0xCBE00859u,0x9782E8ACu,0x9876B107u,0x8498B3ACu,0xCF42219Au,0xE555A062u,0x7A60D10Eu},{110,134,108,163,78,108,139,131,103,133,102,98,125,116,113,143,135,89,106,149,107,68,88,140,66,131,122,109,121,159,121,101,112,122,164,88,38,97,96,72,137,146,128,95,193,161,110,175,110,96,101,122,105,137,56,115,122,181,165,139,119,129,118,78},{0xBD4ACF58u,0x3E5BB5F4u,0xBD92794Eu,0x3F089D72u,0xBECDA073u,0xBD92794Eu,0x3E8A05FFu,0x3E39E8BBu}},
        {"t5",160,false,0x00000000u,0x0000u,18894u,0x00173B1Bu,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u},{96,95,137,59,113,157,165,143,68,147,137,130,153,116,99,115,128,96,134,128,128,96,137,161,101,124,122,95,107,138,100,94,119,122,171,123,38,83,124,114,130,146,142,88,144,119,96,147,75,103,94,150,91,123,49,122,136,209,151,132,133,143,125,85},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t5",32,false,0x00000000u,0x0000u,3459u,0x0000DCD3u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u},{124,76,52,148,64,150,168,79,68,140,109,91,125,123,134,108,128,117,106,100,107,68,137,154,73,145,108,67,107,131,79,73},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t6",256,true,0x3D16A4F8u,0x3555u,29236u,0x0038D490u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u,0xF4B8B651u,0xAC2E0A68u,0xC104A7F9u,0xEA8E0D84u,0x4CED9B7Bu,0x0FD213FAu,0xF803D0ACu,0xC0D42547u,0xCBE00859u,0x9782E8ACu,0x9876B107u,0x8498B3ACu,0xCF42219Au,0xE555A062u,0x7A60D10Eu,0x686504EEu,0xD7ECB2D2u,0x776C9329u,0x4431F40Du,0x2CBD43F5u,0x1CB79314u,0x3479EBBEu,0x28CBC819u},{102,110,116,167,91,120,156,160,107,121,118,98,131,118,119,150,155,77,98,121,136,92,124,154,64,154,120,60,99,169,108,64,129,150,148,127,57,81,111,78,130,140,109,90,153,133,138,182,104,113,113,135,56,94,73,86,111,187,149,177,118,138,88,72},{0xBE03C81Cu,0xBCFB0341u,0x3D2FB57Bu,0x3F2B009Eu,0xBE86EB59u,0x3DBC4270u,0x3F087CF8u,0x3F1509EFu}},
        {"t6",160,false,0x00000000u,0x0000u,18658u,0x0016F249u,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du,0x89CA4F1Du,0xC5186E29u,0xD37862A7u,0x3AB14B11u,0x69BF3DF8u,0x4E0F25F8u,0xFCBE64A0u,0x3565EA15u,0x8CC6CEC6u,0xF6DAAD69u,0xCD8C4692u,0xEE9AA39Du,0xE7C283C9u,0x40C4FA94u,0x2D54BEBFu,0xEAE37C3Eu,0x29FB2F0Cu,0xCF4BA921u,0xF79556D6u,0xF4B8B651u,0xAC2E0A68u,0xC104A7F9u,0xEA8E0D84u,0x4CED9B7Bu},{120,99,133,79,109,117,149,126,92,127,133,130,149,94,92,120,128,80,134,136,130,86,121,157,67,154,123,75,75,166,90,61,102,150,154,124,60,84,132,96,115,143,130,78,162,142,135,185,74,86,116,147,83,100,52,116,147,169,146,174,139,138,103,78},{0u,0u,0u,0u,0u,0u,0u,0u}},
        {"t6",32,false,0x00000000u,0x0000u,3540u,0x0000E2CDu,{0x87985AA5u,0x155B24A3u,0x4820F4C4u,0x81B3AC98u,0x703A0788u,0x29A8E24Du},{108,60,52,172,100,153,146,84,92,148,97,87,131,118,125,132,152,89,122,100,124,68,97,133,91,130,132,87,84,166,102,58},{0u,0u,0u,0u,0u,0u,0u,0u}},
    };
    EXPECT_EQ(vecs.size(), 19u);

    for (const auto& v : vecs) {
        const ink::FitqCodeSpec* spec = ink::fitq_code_by_name(v.code);
        EXPECT_TRUE(spec != nullptr);
        EXPECT_EQ(ink::fitq_ring_words(*spec, static_cast<uint64_t>(v.ring)), v.words.size());
        EXPECT_EQ(ink::fitq_check_pad_bits(*spec, v.words.data(), v.ring), 0);

        uint8_t q[256] = {};
        if (v.ring == 256) {
            ink::fitq_decode_tile_u8(*spec, v.words.data(), q);
        } else {
            ink::fitq_decode_ring_u8(*spec, v.words.data(), v.ring, q);
        }

        for (size_t i = 0; i < v.q.size(); ++i) {
            EXPECT_EQ(q[i], v.q[i]);
        }

        uint32_t sum = 0u;
        uint32_t chk = 0u;
        for (int i = 0; i < v.ring; ++i) {
            sum += static_cast<uint32_t>(q[i]);
            chk += static_cast<uint32_t>(i + 1) * static_cast<uint32_t>(q[i]);
        }
        EXPECT_EQ(sum, v.sum);
        EXPECT_EQ(chk, v.check);

        if (v.ring == 256) {
            int8_t q_s8[256] = {};
            ink::fitq_dequant_tile_i8(*spec, v.words.data(), q_s8);
            for (int i = 0; i < 256; ++i) {
                EXPECT_EQ(static_cast<uint8_t>(static_cast<uint8_t>(q_s8[i]) ^ 0x80u), q[i]);
            }
            const int32_t c256_s8 = ink::fitq_s8_centre256(*spec);
            EXPECT_EQ(c256_s8, spec->centre256 - 32768);
        }

        if (v.has_w) {
            const double unit = static_cast<double>(u32_to_f32(v.unit_bits));
            for (int i = 0; i < 8; ++i) {
                float w = ink::fitq_packed_weight(*spec, q[i], unit, v.srow_bits);
                EXPECT_EQ(f32_to_u32(w), v.w_bits[i]);
            }
        }
    }

    const char* bad_codes[] = {"t7", "t1", "T3", "t3 ", "unknown", ""};
    for (const char* bc : bad_codes) {
        EXPECT_TRUE(ink::fitq_code_by_name(bc) == nullptr);
    }

    const char* all_codes[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
    const uint32_t zeros[48] = {};
    for (const char* sc : all_codes) {
        const ink::FitqCodeSpec* spec = ink::fitq_code_by_name(sc);
        EXPECT_TRUE(spec != nullptr);
        uint8_t q[256] = {};
        ink::fitq_decode_tile_u8(*spec, zeros, q);
        for (int i = 0; i < 256; ++i) EXPECT_EQ(q[i], 0u);
    }

    uint32_t bad_t2p5_32[3] = {0u, 0u, 1u};
    EXPECT_TRUE(ink::fitq_check_pad_bits(*ink::fitq_code_by_name("t2p5"), bad_t2p5_32, 32) != 0);
    uint32_t bad_t3p5_32[4] = {0u, 1u, 0u, 0u};
    EXPECT_TRUE(ink::fitq_check_pad_bits(*ink::fitq_code_by_name("t3p5"), bad_t3p5_32, 32) != 0);
    uint32_t bad_t3p5_160[18] = {};
    bad_t3p5_160[7] = 1u;
    EXPECT_TRUE(ink::fitq_check_pad_bits(*ink::fitq_code_by_name("t3p5"), bad_t3p5_160, 160) != 0);
    uint32_t bad_ring_width[4] = {};
    EXPECT_TRUE(ink::fitq_check_pad_bits(*ink::fitq_code_by_name("t5"), bad_ring_width, 16) != 0);
}

static void test_fitq_hadamard_signs_and_dequant_kinds() {
    const size_t blocks[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u};
    for (size_t b : blocks) {
        const size_t len = (b < 32u) ? 32u : b;
        std::vector<double> orig(len);
        std::vector<uint32_t> signs((len + 31u) / 32u, 0u);
        for (size_t i = 0; i < len; ++i) {
            orig[i] = std::sin(static_cast<double>(i) * 0.37 + 0.1) * 1.75;
            if ((i * 7u + 3u) & 1u) signs[i >> 5] |= (1u << (i & 31u));
        }
        EXPECT_TRUE(ink::fitq_check_unused_sign_bits(signs.data(), len));

        std::vector<double> v = orig;
        ink::fitq_apply_rot_f64(v.data(), len, b, signs.data());
        ink::fitq_apply_rot_inv_f64(v.data(), len, b, signs.data());
        for (size_t i = 0; i < len; ++i) {
            EXPECT_TRUE(std::fabs(v[i] - orig[i]) < 1e-12);
        }

        std::vector<float> vf(len);
        for (size_t i = 0; i < len; ++i) vf[i] = static_cast<float>(orig[i]);
        ink::fitq_apply_rot_f32(vf.data(), len, b, signs.data());
        ink::fitq_apply_rot_inv_f32(vf.data(), len, b, signs.data());
        for (size_t i = 0; i < len; ++i) {
            EXPECT_TRUE(std::fabs(vf[i] - static_cast<float>(orig[i])) < 1e-5f);
        }
    }

    uint32_t dirty_signs[1] = {0xFFFF0000u};
    EXPECT_TRUE(!ink::fitq_check_unused_sign_bits(dirty_signs, 16u));

    const uint8_t plain_u8[4] = {0u, 128u, 255u, 130u};
    const uint16_t scales[2] = {0x3C00u, 0x3800u};
    float int8_out[4] = {};
    ink::fitq_dequant_int8row_f32(plain_u8, scales, 2u, 2u, int8_out);
    EXPECT_TRUE(std::fabs(int8_out[0] - (-128.0f)) < 1e-6f);
    EXPECT_TRUE(std::fabs(int8_out[1] - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(int8_out[2] - 63.5f) < 1e-6f);
    EXPECT_TRUE(std::fabs(int8_out[3] - 1.0f) < 1e-6f);

    const uint16_t bf16_raw[2] = {0x3F80u, 0xC000u};
    float exact_out[2] = {};
    ink::fitq_dequant_exact_f32(ink::FitqDtype::BF16, reinterpret_cast<const uint8_t*>(bf16_raw), 2u, exact_out);
    EXPECT_TRUE(std::fabs(exact_out[0] - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(exact_out[1] - (-2.0f)) < 1e-6f);

    const uint8_t f8_e4m3[2] = {0x38u, 0xB8u};
    ink::fitq_dequant_exact_f32(ink::FitqDtype::F8_E4M3, f8_e4m3, 2u, exact_out);
    EXPECT_TRUE(std::fabs(exact_out[0] - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(exact_out[1] - (-1.0f)) < 1e-6f);

    const uint8_t f8_e5m2[2] = {0x3Cu, 0xBCu};
    ink::fitq_dequant_exact_f32(ink::FitqDtype::F8_E5M2, f8_e5m2, 2u, exact_out);
    EXPECT_TRUE(std::fabs(exact_out[0] - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(exact_out[1] - (-1.0f)) < 1e-6f);

    const ink::FitqCodeSpec* t4_spec = ink::fitq_code_by_name("t4");
    EXPECT_TRUE(t4_spec != nullptr);
    const size_t N = 16u;
    const size_t K = 32u;
    std::vector<uint32_t> streams(2u * t4_spec->W);
    uint32_t xs = 0x12345678u;
    for (auto& w : streams) {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        w = xs;
    }
    std::vector<uint16_t> s_row(N, 0x3555u);
    uint32_t sign_in[1] = {0xA5A55A5Au};
    uint32_t sign_out[1] = {0x000055AAu};

    ink::FitqTensorMeta m;
    m.name = "test.packed";
    m.kind = ink::FitqKind::Packed;
    m.code = ink::FitqCode::T4;
    m.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
    m.unit = static_cast<double>(fitq_test::u32_to_f32(0x3DF62ACFu));
    m.unit_f32 = fitq_test::u32_to_f32(0x3DF62ACFu);
    m.rot_in = 32u;
    m.rot_out = 16u;

    std::vector<float> W(N * K, 0.0f);
    ink::fitq_dequant_matrix_f32(m, reinterpret_cast<const uint8_t*>(streams.data()), s_row.data(), sign_in, sign_out, W.data());

    std::vector<float> x(K);
    for (size_t j = 0; j < K; ++j) x[j] = std::cos(static_cast<double>(j) * 0.23) * 0.8f;

    std::vector<float> y_ref(N, 0.0f);
    for (size_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (size_t j = 0; j < K; ++j) acc += static_cast<double>(W[r * K + j]) * static_cast<double>(x[j]);
        y_ref[r] = static_cast<float>(acc);
    }

    std::vector<float> y_lin(N, 0.0f);
    ink::fitq_linear_f32(m, reinterpret_cast<const uint8_t*>(streams.data()), s_row.data(), sign_in, sign_out, x.data(), y_lin.data());
    for (size_t r = 0; r < N; ++r) {
        EXPECT_TRUE(std::fabs(y_lin[r] - y_ref[r]) < 1e-4f);
    }

    std::vector<float> y_a8(N, 0.0f);
    ink::fitq_linear_a8_f32(m, reinterpret_cast<const uint8_t*>(streams.data()), s_row.data(), sign_in, sign_out, x.data(), y_a8.data());
    for (size_t r = 0; r < N; ++r) {
        EXPECT_TRUE(std::fabs(y_a8[r] - y_ref[r]) < 0.05f);
    }
}

static void test_fitq_synthetic_container_roundtrip_and_negative_security() {
    using namespace fitq_test;
    namespace fs = std::filesystem;

    static std::atomic<uint64_t> dir_seq{0};
    const uint64_t tick = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(::_getpid());
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    fs::path tmp_dir;
    std::error_code ec;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t seq = dir_seq.fetch_add(1u, std::memory_order_relaxed);
        fs::path candidate = fs::temp_directory_path() /
                             ("warpgrid_fitq_test_" + std::to_string(pid) + "_" +
                              std::to_string(tick) + "_" + std::to_string(seq));
        ec.clear();
        if (fs::create_directory(candidate, ec) && !ec) {
            tmp_dir = candidate;
            break;
        }
    }
    EXPECT_TRUE(!tmp_dir.empty());

    struct DirGuard {
        fs::path p;
        ~DirGuard() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } guard{tmp_dir};

    std::vector<uint8_t> sign_in_bytes(4u, 0u);
    sign_in_bytes[0] = 0x5Au;
    sign_in_bytes[1] = 0xA5u;

    std::vector<uint8_t> sign_out_bytes(4u, 0u);
    sign_out_bytes[0] = 0x33u;
    sign_out_bytes[1] = 0xCCu;

    const ink::FitqCodeSpec* t4 = ink::fitq_code_by_name("t4");
    EXPECT_TRUE(t4 != nullptr);
    std::vector<uint32_t> t4_words(t4->W);
    uint32_t xs = 0x12345678u;
    for (auto& w : t4_words) {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        w = xs;
    }
    std::vector<uint8_t> packed_streams(t4_words.size() * 4u);
    std::memcpy(packed_streams.data(), t4_words.data(), packed_streams.size());

    std::vector<uint16_t> srow16(16u, 0x3555u);
    std::vector<uint8_t> srow16_bytes(32u);
    std::memcpy(srow16_bytes.data(), srow16.data(), 32u);

    std::vector<uint8_t> plain8_u8(256u);
    for (size_t i = 0; i < 256u; ++i) plain8_u8[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);

    std::vector<uint16_t> scale2(2u, 0x3C00u);
    std::vector<uint8_t> scale2_bytes(4u);
    std::memcpy(scale2_bytes.data(), scale2.data(), 4u);
    std::vector<uint8_t> int8row_u8(64u, 130u);

    const ink::FitqCodeSpec* t2p5 = ink::fitq_code_by_name("t2p5");
    EXPECT_TRUE(t2p5 != nullptr);
    const uint64_t pr_stride = ink::fitq_packedrow_stride_words(*t2p5, 288u);
    EXPECT_EQ(pr_stride, 20u + 3u);
    std::vector<uint32_t> pr_words(2u * pr_stride, 0u);
    std::vector<uint8_t> pr_bytes(pr_words.size() * 4u);
    std::memcpy(pr_bytes.data(), pr_words.data(), pr_bytes.size());

    std::vector<float> exact_vals = {1.5f, -2.25f, 3.75f, 0.5f};
    std::vector<uint8_t> exact_bytes(exact_vals.size() * 4u);
    std::memcpy(exact_bytes.data(), exact_vals.data(), exact_bytes.size());

    std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
    std::map<std::string, std::string> bodies;

    parts["L0.in.proj"]["bits"] = sign_in_bytes;
    bodies["L0.in.proj"] = "\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]";

    parts["embed.weight"]["scale"] = scale2_bytes;
    parts["embed.weight"]["u8"] = int8row_u8;
    bodies["embed.weight"] = "\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[2,32]";

    parts["layers.0.norm.weight"]["data"] = exact_bytes;
    bodies["layers.0.norm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"role\":\"norms\",\"shape\":[4]";

    parts["layers.0.proj.weight"]["out_signs"] = sign_out_bytes;
    parts["layers.0.proj.weight"]["s_row"] = srow16_bytes;
    parts["layers.0.proj.weight"]["streams"] = packed_streams;
    bodies["layers.0.proj.weight"] =
        "\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"t4\",\"effort\":\"e1\",\"kS\":16,\"kind\":\"packed\","
        "\"layer\":0,\"role\":\"attn\",\"rot_in\":16,\"rot_out\":16,\"shape\":[16,16],"
        "\"sign_in\":\"L0.in.proj\",\"unit\":0.12019883841276169";

    parts["lm_head.weight"]["s_row"] = srow16_bytes;
    parts["lm_head.weight"]["u8"] = plain8_u8;
    bodies["lm_head.weight"] =
        "\"kind\":\"plain8\",\"layer\":-1,\"role\":\"head\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.proj\"";

    parts["table.weight"]["scale"] = scale2_bytes;
    parts["table.weight"]["streams"] = pr_bytes;
    bodies["table.weight"] =
        "\"L\":32,\"V\":4,\"centre\":126.35546875,\"code\":\"t2p5\",\"effort\":\"e1\",\"kS\":10,\"kind\":\"packedrow\","
        "\"layer\":-1,\"role\":\"table\",\"shape\":[2,288],\"unit\":0.020539404824376106";

    const auto valid_bytes = build_synthetic_fitq_bytes(parts, bodies);
    const fs::path fitq_path = tmp_dir / "model.fitq";
    write_file_bytes(fitq_path, valid_bytes);

    EXPECT_EQ(ink::find_fitq_file(tmp_dir.string()), fitq_path.string());

    ink::FitqFile ff;
    ff.open(tmp_dir.string(), true);
    EXPECT_TRUE(ff.is_open());
    EXPECT_EQ(ff.names().layers, "layers.");
    EXPECT_EQ(ff.names().experts, "mlp.experts");
    EXPECT_EQ(ff.names().embedding, "embed.weight");
    EXPECT_EQ(ff.names().head, "lm_head.weight");
    EXPECT_EQ(ff.tensors().size(), 6u);
    EXPECT_EQ(ff.weights_sha256().size(), 64u);
    EXPECT_EQ(ff.signature().size(), 64u);

    auto span = ff.part_span("layers.0.proj.weight", "streams");
    EXPECT_TRUE(span.first != nullptr);
    EXPECT_EQ(span.second, packed_streams.size());
    EXPECT_EQ(std::memcmp(span.first, packed_streams.data(), packed_streams.size()), 0);

    auto exact_decoded = ff.dequant_matrix_f32("layers.0.norm.weight");
    EXPECT_EQ(exact_decoded.size(), 4u);
    for (size_t i = 0; i < 4u; ++i) EXPECT_EQ(exact_decoded[i], exact_vals[i]);

    auto W_packed = ff.dequant_matrix_f32("layers.0.proj.weight");
    EXPECT_EQ(W_packed.size(), 256u);
    float x16[16];
    for (int i = 0; i < 16; ++i) x16[i] = static_cast<float>(i - 7) * 0.25f;
    float y_lin[16] = {};
    ff.linear_f32("layers.0.proj.weight", x16, y_lin);
    for (int r = 0; r < 16; ++r) {
        double acc = 0.0;
        for (int c = 0; c < 16; ++c) acc += static_cast<double>(W_packed[r * 16 + c]) * static_cast<double>(x16[c]);
        EXPECT_TRUE(std::fabs(y_lin[r] - static_cast<float>(acc)) < 1e-4f);
    }

    auto pr_decoded = ff.dequant_matrix_f32("table.weight");
    EXPECT_EQ(pr_decoded.size(), 2u * 288u);

    const fs::path second_fitq = tmp_dir / "extra.fitq";
    write_file_bytes(second_fitq, valid_bytes);
    bool threw_multi = false;
    try {
        (void)ink::find_fitq_file(tmp_dir.string());
    } catch (const std::exception&) {
        threw_multi = true;
    }
    EXPECT_TRUE(threw_multi);
    fs::remove(second_fitq, ec);

    const fs::path empty_dir = tmp_dir / "empty_sub";
    fs::create_directories(empty_dir);
    bool threw_empty = false;
    try {
        (void)ink::find_fitq_file(empty_dir.string());
    } catch (const std::exception&) {
        threw_empty = true;
    }
    EXPECT_TRUE(threw_empty);

    auto expect_open_fails = [&](const std::vector<uint8_t>& bad_data, const char* tag) {
        const fs::path p = tmp_dir / (std::string("bad_") + tag + ".fitq");
        write_file_bytes(p, bad_data);
        bool failed = false;
        try {
            ink::FitqFile bad_ff;
            bad_ff.open(p.string(), true);
        } catch (const std::exception&) {
            failed = true;
        }
        fs::remove(p, ec);
        return failed;
    };

    {
        auto bad = valid_bytes;
        bad[0] = 'X';
        EXPECT_TRUE(expect_open_fails(bad, "magic"));
    }
    {
        auto bad = valid_bytes;
        bad[4] = 2u;
        EXPECT_TRUE(expect_open_fails(bad, "version"));
    }
    {
        auto bad = valid_bytes;
        uint64_t hlen = 0;
        std::memcpy(&hlen, bad.data() + 8, 8);
        hlen += 1u;
        std::memcpy(bad.data() + 8, &hlen, 8);
        EXPECT_TRUE(expect_open_fails(bad, "unaligned_hdr"));
    }
    {
        auto bad = valid_bytes;
        bad.push_back(0u);
        EXPECT_TRUE(expect_open_fails(bad, "trailing_byte"));
    }
    {
        auto bad = valid_bytes;
        bad[bad.size() - 1u] ^= 0xFFu;
        EXPECT_TRUE(expect_open_fails(bad, "payload_sha"));
    }
    {
        const uint8_t overflow_prefix[16] = {
            'F', 'I', 'T', 'Q', 1, 0, 0, 0,
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
        };
        bool threw_ovf = false;
        try {
            (void)ink::fitq_parse_container_prefix(overflow_prefix, 16u);
        } catch (const std::exception&) {
            threw_ovf = true;
        }
        EXPECT_TRUE(threw_ovf);
    }
    {
        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> uparts;
        std::map<std::string, std::string> ubodies;
        uparts["u.weight"]["data"] = exact_bytes;
        ubodies["u.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        auto bad_unaligned = build_synthetic_fitq_bytes(uparts, ubodies);
        std::string s(bad_unaligned.begin() + 16, bad_unaligned.begin() + 16 + 400);
        size_t ppos = s.find("[0,16]");
        if (ppos != std::string::npos) {
            bad_unaligned[16 + ppos + 1] = '4';
            EXPECT_TRUE(expect_open_fails(bad_unaligned, "unaligned_part"));
        }
    }
    {
        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> ovparts;
        std::map<std::string, std::string> ovbodies;
        ovparts["ov.weight"]["data"] = exact_bytes;
        ovbodies["ov.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        auto bad_oob = build_synthetic_fitq_bytes(ovparts, ovbodies);
        std::string s(bad_oob.begin() + 16, bad_oob.end());
        size_t ppos = s.find("[0,16]");
        if (ppos != std::string::npos) {
            bad_oob[16 + ppos + 3] = '9';
            bad_oob[16 + ppos + 4] = '9';
            EXPECT_TRUE(expect_open_fails(bad_oob, "oob_size"));
        }
    }
    {
        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> dparts;
        std::map<std::string, std::string> dbodies;
        dparts["a.weight"]["data"] = exact_bytes;
        dbodies["a.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        auto bad_dup = build_synthetic_fitq_bytes(dparts, dbodies, "\"extra\":1,\"extra\":2");
        EXPECT_TRUE(expect_open_fails(bad_dup, "dup_key"));
        auto bad_escaped_dup = build_synthetic_fitq_bytes(dparts, dbodies, "\"tag\":1,\"\\u0074ag\":2");
        EXPECT_TRUE(expect_open_fails(bad_escaped_dup, "escaped_dup_key"));
    }
    {
        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> gparts;
        std::map<std::string, std::string> gbodies;
        gparts["a.weight"]["data"] = exact_bytes;
        gbodies["a.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        gparts["b.weight"]["data"] = exact_bytes;
        gbodies["b.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        auto bad_gap = build_synthetic_fitq_bytes(gparts, gbodies);
        uint64_t hlen = 0;
        std::memcpy(&hlen, bad_gap.data() + 8, 8);
        bad_gap[16u + hlen + 20u] = 0xAAu;
        EXPECT_TRUE(expect_open_fails(bad_gap, "nonzero_gap"));
    }
    {
        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> kparts;
        std::map<std::string, std::string> kbodies;
        kparts["a.weight"]["data"] = exact_bytes;
        kbodies["a.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        kparts["future.weight"]["data"] = exact_bytes;
        kbodies["future.weight"] = "\"kind\":\"future_kind_v2\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
        auto unk_bytes = build_synthetic_fitq_bytes(kparts, kbodies);
        const fs::path up = tmp_dir / "unknown_rec.fitq";
        write_file_bytes(up, unk_bytes);
        ink::FitqFile uff;
        uff.open(up.string(), true);
        EXPECT_EQ(uff.skipped_unknown_tensors().size(), 1u);
        EXPECT_EQ(uff.skipped_unknown_tensors()[0].first, "future.weight");
        EXPECT_TRUE(uff.info("future.weight").is_unknown);
        bool threw_req = false;
        try {
            (void)uff.require_known("future.weight");
        } catch (const std::exception&) {
            threw_req = true;
        }
        EXPECT_TRUE(threw_req);
        fs::remove(up, ec);
    }
}

namespace fitq_test {

static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline std::vector<uint8_t> make_f32_vec_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4u);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

static inline std::vector<uint8_t> make_bf16_vec_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t b = f32_to_bf16_bits(v[i]);
        out[2u * i] = static_cast<uint8_t>(b & 0xFFu);
        out[2u * i + 1u] = static_cast<uint8_t>((b >> 8) & 0xFFu);
    }
    return out;
}

static inline std::vector<uint8_t> make_f16_scales_bytes(size_t n, uint16_t bits) {
    std::vector<uint8_t> out(n * 2u);
    for (size_t i = 0; i < n; ++i) {
        out[2u * i] = static_cast<uint8_t>(bits & 0xFFu);
        out[2u * i + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    }
    return out;
}

static inline std::vector<uint8_t> make_u32_pattern_bytes(size_t n_words, uint32_t seed) {
    std::vector<uint8_t> out(n_words * 4u);
    uint32_t st = seed;
    for (size_t i = 0; i < n_words; ++i) {
        st = st * 1664525u + 1013904223u;
        out[4u * i + 0u] = static_cast<uint8_t>(st & 0xFFu);
        out[4u * i + 1u] = static_cast<uint8_t>((st >> 8) & 0xFFu);
        out[4u * i + 2u] = static_cast<uint8_t>((st >> 16) & 0xFFu);
        out[4u * i + 3u] = static_cast<uint8_t>((st >> 24) & 0xFFu);
    }
    return out;
}

static inline void add_packed_tensor(
    std::map<std::string, std::map<std::string, std::vector<uint8_t>>>& parts,
    std::map<std::string, std::string>& bodies,
    const std::string& name,
    const char* code_name,
    int layer,
    const char* role,
    size_t N,
    size_t K,
    uint32_t rot_in,
    const std::string& sign_in,
    uint32_t rot_out,
    uint32_t seed) {
    const ink::FitqCodeSpec* spec = ink::fitq_code_by_name(code_name);
    const size_t n_tiles = (N / 16u) * (K / 16u);
    parts[name]["streams"] = make_u32_pattern_bytes(n_tiles * spec->W, seed);
    parts[name]["s_row"] = make_f16_scales_bytes(N, f32_to_f16_bits(0.125f));
    if (rot_out > 1u) {
        const size_t nw = (N + 31u) / 32u;
        std::vector<uint8_t> os(nw * 4u, 0u);
        uint32_t mask = (N < 32u) ? ((1u << N) - 1u) : 0xFFFFFFFFu;
        uint32_t bits = (0xA55A3CC3u ^ seed) & mask;
        std::memcpy(os.data(), &bits, 4u);
        parts[name]["out_signs"] = std::move(os);
    }
    char cbuf[64];
    std::snprintf(cbuf, sizeof(cbuf), "%.17g", static_cast<double>(spec->centre256) / 256.0);
    std::string body =
        "\"L\":" + std::to_string(spec->L) +
        ",\"V\":" + std::to_string(spec->V) +
        ",\"centre\":" + std::string(cbuf) +
        ",\"code\":\"" + std::string(code_name) + "\"" +
        ",\"effort\":\"fast\"" +
        ",\"kS\":" + std::to_string(spec->kS) +
        ",\"kind\":\"packed\"" +
        ",\"layer\":" + std::to_string(layer) +
        ",\"role\":\"" + std::string(role) + "\"" +
        ",\"rot_in\":" + std::to_string(rot_in) +
        ",\"rot_out\":" + std::to_string(rot_out) +
        ",\"shape\":[" + std::to_string(N) + "," + std::to_string(K) + "]" +
        ",\"sign_in\":" + (rot_in > 1u ? json::escape_str(sign_in) : std::string("null")) +
        ",\"unit\":0.0078125";
    bodies[name] = std::move(body);
}

static inline void add_plain8_tensor(
    std::map<std::string, std::map<std::string, std::vector<uint8_t>>>& parts,
    std::map<std::string, std::string>& bodies,
    const std::string& name,
    int layer,
    const char* role,
    size_t N,
    size_t K,
    uint32_t rot_in,
    const std::string& sign_in,
    uint32_t rot_out,
    uint32_t seed) {
    std::vector<uint8_t> u8(N * K);
    uint32_t st = seed;
    for (size_t i = 0; i < u8.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        u8[i] = static_cast<uint8_t>(112u + ((st >> 24) & 31u));
    }
    parts[name]["u8"] = std::move(u8);
    parts[name]["s_row"] = make_f16_scales_bytes(N, f32_to_f16_bits(0.015625f));
    if (rot_out > 1u) {
        const size_t nw = (N + 31u) / 32u;
        std::vector<uint8_t> os(nw * 4u, 0u);
        uint32_t mask = (N < 32u) ? ((1u << N) - 1u) : 0xFFFFFFFFu;
        uint32_t bits = (0x5AA5C33Cu ^ seed) & mask;
        std::memcpy(os.data(), &bits, 4u);
        parts[name]["out_signs"] = std::move(os);
    }
    bodies[name] =
        "\"kind\":\"plain8\""
        ",\"layer\":" + std::to_string(layer) +
        ",\"role\":\"" + std::string(role) + "\"" +
        ",\"rot_in\":" + std::to_string(rot_in) +
        ",\"rot_out\":" + std::to_string(rot_out) +
        ",\"shape\":[" + std::to_string(N) + "," + std::to_string(K) + "]" +
        ",\"sign_in\":" + (rot_in > 1u ? json::escape_str(sign_in) : std::string("null"));
}

static inline void ref_matvec_f32(const std::vector<float>& W, size_t N, size_t K, const float* x, float* y) {
    for (size_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (size_t c = 0; c < K; ++c) acc += static_cast<double>(W[r * K + c]) * static_cast<double>(x[c]);
        y[r] = static_cast<float>(acc);
    }
}

}

static void test_fitq_auto_detect_and_ambiguous_dir() {
    using namespace fitq_test;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq_detect_" + std::to_string(getpid()));
    fs::remove_all(base, ec);
    const fs::path single_dir = base / "single";
    const fs::path multi_dir = base / "multi";
    const fs::path plain_dir = base / "plain_cfg";
    fs::create_directories(single_dir, ec);
    fs::create_directories(multi_dir, ec);
    fs::create_directories(plain_dir, ec);

    const std::string cfg_json =
        "{\"model_type\":\"llama\",\"hidden_size\":32,\"num_hidden_layers\":1,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"intermediate_size\":32,"
        "\"vocab_size\":32,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0}";
    std::vector<uint8_t> cfg_bytes(cfg_json.begin(), cfg_json.end());

    std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
    std::map<std::string, std::string> bodies;
    parts["n.weight"]["data"] = make_f32_vec_bytes({1.0f, 1.0f, 1.0f, 1.0f});
    bodies["n.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[4]";
    const auto fitq_bytes = build_synthetic_fitq_bytes(parts, bodies);

    write_file_bytes(single_dir / "config.json", cfg_bytes);
    write_file_bytes(single_dir / "model.fitq", fitq_bytes);

    write_file_bytes(multi_dir / "config.json", cfg_bytes);
    write_file_bytes(multi_dir / "a.fitq", fitq_bytes);
    write_file_bytes(multi_dir / "b.fitq", fitq_bytes);

    write_file_bytes(plain_dir / "config.json", cfg_bytes);

    const ink::ModelFamilyInfo f_single = ink::detect_model_family(single_dir.string());
    EXPECT_TRUE(f_single.source == ink::ModelSource::Fitq);
    EXPECT_TRUE(f_single.runnable_generic);
    EXPECT_TRUE(ink::routes_to_generic(f_single));

    const ink::ModelFamilyInfo f_multi = ink::detect_model_family(multi_dir.string());
    EXPECT_TRUE(f_multi.family == ink::ModelFamily::Unknown);
    EXPECT_TRUE(!f_multi.runnable_generic);
    EXPECT_TRUE(f_multi.note.find("Ambiguous FITQ") != std::string::npos ||
                f_multi.note.find(".fitq") != std::string::npos);

    bool load_multi_threw = false;
    try {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.load(multi_dir.string(), 64, 16, 1);
    } catch (const std::exception&) {
        load_multi_threw = true;
    }
    EXPECT_TRUE(load_multi_threw);

    const ink::ModelFamilyInfo f_plain = ink::detect_model_family(plain_dir.string());
    EXPECT_TRUE(f_plain.source == ink::ModelSource::ConfigJson);
    EXPECT_TRUE(f_plain.family == ink::ModelFamily::LlamaGeneric);

    std::string resolved_cfg;
    EXPECT_TRUE(ink::detail::resolve_safe_child_path(single_dir.string(), "config.json", resolved_cfg));
    EXPECT_TRUE(!ink::detail::resolve_safe_child_path(single_dir.string(), "../config.json", resolved_cfg));
    EXPECT_TRUE(!ink::detail::resolve_safe_child_path(single_dir.string() + "/../single", "config.json", resolved_cfg));
    EXPECT_TRUE(!ink::detail::resolve_safe_child_path(single_dir.string(), "sub/config.json", resolved_cfg));

    fs::remove_all(base, ec);
}

static void test_fitq_e2e_tiny_transformer_forward_parity() {
    using namespace fitq_test;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq_e2e_" + std::to_string(getpid()));
    fs::remove_all(base, ec);

    const int D = 32;
    const int I = 32;
    const int V = 32;
    const int H = 2;
    const int HD = 16;

    {
        const fs::path dir = base / "dense";
        fs::create_directories(dir, ec);
        const std::string cfg_json =
            "{\"model_type\":\"llama\",\"hidden_size\":32,\"num_hidden_layers\":1,"
            "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"intermediate_size\":32,"
            "\"head_dim\":16,\"vocab_size\":32,\"max_position_embeddings\":64,"
            "\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"tie_word_embeddings\":false}";
        write_file_bytes(dir / "config.json", std::vector<uint8_t>(cfg_json.begin(), cfg_json.end()));

        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
        std::map<std::string, std::string> bodies;

        std::vector<uint8_t> sign_bits(4u);
        const uint32_t s_pat = 0x96A5C35Au;
        std::memcpy(sign_bits.data(), &s_pat, 4u);
        parts["signs.in_32"]["bits"] = sign_bits;
        bodies["signs.in_32"] = "\"block\":32,\"kind\":\"signs\",\"layer\":-1,\"n\":32,\"role\":\"signs\",\"shape\":[32]";

        std::vector<uint8_t> emb_u8(V * D);
        for (int r = 0; r < V; ++r) {
            for (int c = 0; c < D; ++c) {
                emb_u8[static_cast<size_t>(r * D + c)] = static_cast<uint8_t>(96 + ((r * 13 + c * 7) & 63));
            }
        }
        parts["embed.weight"]["u8"] = std::move(emb_u8);
        parts["embed.weight"]["scale"] = make_f16_scales_bytes(V, f32_to_f16_bits(0.03125f));
        bodies["embed.weight"] = "\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[32,32]";

        std::vector<float> ones_f32(D, 1.0f);
        for (int i = 0; i < D; ++i) ones_f32[static_cast<size_t>(i)] = 0.85f + 0.01f * static_cast<float>(i);
        parts["model.norm.weight"]["data"] = make_f32_vec_bytes(ones_f32);
        bodies["model.norm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[32]";

        parts["layers.0.input_layernorm.weight"]["data"] = make_f32_vec_bytes(ones_f32);
        bodies["layers.0.input_layernorm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"role\":\"norms\",\"shape\":[32]";

        parts["layers.0.post_attention_layernorm.weight"]["data"] = make_bf16_vec_bytes(ones_f32);
        bodies["layers.0.post_attention_layernorm.weight"] = "\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":0,\"role\":\"norms\",\"shape\":[32]";

        add_packed_tensor(parts, bodies, "layers.0.self_attn.q_proj.weight", "t3", 0, "attn", D, D, 32u, "signs.in_32", 16u, 11u);
        add_packed_tensor(parts, bodies, "layers.0.self_attn.k_proj.weight", "t4", 0, "attn", D, D, 32u, "signs.in_32", 1u, 22u);
        add_packed_tensor(parts, bodies, "layers.0.self_attn.v_proj.weight", "t2", 0, "attn", D, D, 1u, "", 1u, 33u);
        add_plain8_tensor(parts, bodies, "layers.0.self_attn.o_proj.weight", 0, "attn", D, D, 32u, "signs.in_32", 1u, 44u);
        add_packed_tensor(parts, bodies, "layers.0.mlp.gate_proj.weight", "t5", 0, "mlp", I, D, 32u, "signs.in_32", 1u, 55u);
        add_packed_tensor(parts, bodies, "layers.0.mlp.up_proj.weight", "t3p5", 0, "mlp", I, D, 32u, "signs.in_32", 1u, 66u);
        add_packed_tensor(parts, bodies, "layers.0.mlp.down_proj.weight", "t6", 0, "mlp", D, I, 32u, "signs.in_32", 16u, 77u);
        add_plain8_tensor(parts, bodies, "lm_head.weight", -1, "head", V, D, 32u, "signs.in_32", 16u, 88u);

        const auto fbytes = build_synthetic_fitq_bytes(parts, bodies);
        write_file_bytes(dir / "tiny_dense.fitq", fbytes);

        ink::GenericTransformerModel model;
        model.quiet = true;
        model.n_threads = 2;
        model.load(dir.string(), 64, 16, 1);
        EXPECT_TRUE(model.is_fitq());

        const int32_t prompt[3] = {1, 5, 11};
        std::vector<float> got_logits0, got_logits1;
        model.forward_logits(prompt, 3, 0, got_logits0, 0);
        const int32_t got_tok0 = static_cast<int32_t>(std::max_element(got_logits0.begin(), got_logits0.end()) - got_logits0.begin());
        model.forward_logits(&got_tok0, 1, 3, got_logits1, 0);
        const int32_t got_tok1 = static_cast<int32_t>(std::max_element(got_logits1.begin(), got_logits1.end()) - got_logits1.begin());

        ink::FitqFile ff;
        ff.open((dir / "tiny_dense.fitq").string(), true);
        const auto emb = ff.dequant_matrix_f32("embed.weight");
        const auto n_in = ff.dequant_matrix_f32("layers.0.input_layernorm.weight");
        const auto n_ff = ff.dequant_matrix_f32("layers.0.post_attention_layernorm.weight");
        const auto n_out = ff.dequant_matrix_f32("model.norm.weight");
        const auto wq = ff.dequant_matrix_f32("layers.0.self_attn.q_proj.weight");
        const auto wk = ff.dequant_matrix_f32("layers.0.self_attn.k_proj.weight");
        const auto wv = ff.dequant_matrix_f32("layers.0.self_attn.v_proj.weight");
        const auto wo = ff.dequant_matrix_f32("layers.0.self_attn.o_proj.weight");
        const auto wg = ff.dequant_matrix_f32("layers.0.mlp.gate_proj.weight");
        const auto wu = ff.dequant_matrix_f32("layers.0.mlp.up_proj.weight");
        const auto wd = ff.dequant_matrix_f32("layers.0.mlp.down_proj.weight");
        const auto wh = ff.dequant_matrix_f32("lm_head.weight");

        const int32_t seq[4] = {1, 5, 11, got_tok0};
        std::vector<std::vector<float>> k_cache(4, std::vector<float>(D, 0.0f));
        std::vector<std::vector<float>> v_cache(4, std::vector<float>(D, 0.0f));
        std::vector<float> ref_logits_step2(V), ref_logits_step3(V);
        for (int pos = 0; pos < 4; ++pos) {
            std::vector<float> x(emb.begin() + seq[pos] * D, emb.begin() + (seq[pos] + 1) * D);
            std::vector<float> xn(D), q(D), k(D), v(D), ao(D), o(D);
            ink::rms_norm_row(x.data(), n_in.data(), xn.data(), D, 1e-6f);
            ref_matvec_f32(wq, D, D, xn.data(), q.data());
            ref_matvec_f32(wk, D, D, xn.data(), k.data());
            ref_matvec_f32(wv, D, D, xn.data(), v.data());
            std::vector<float> cs(HD);
            model.rope.angles(pos, cs.data());
            for (int h = 0; h < H; ++h) {
                ink::RopeTable::apply(q.data() + h * HD, cs.data(), HD, model.cfg.rope_neox);
                ink::RopeTable::apply(k.data() + h * HD, cs.data(), HD, model.cfg.rope_neox);
            }
            k_cache[static_cast<size_t>(pos)] = k;
            v_cache[static_cast<size_t>(pos)] = v;
            const float inv_s = 1.0f / std::sqrt(static_cast<float>(HD));
            for (int h = 0; h < H; ++h) {
                std::vector<float> sc(static_cast<size_t>(pos + 1));
                float mx = -1e30f;
                for (int j = 0; j <= pos; ++j) {
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += q[h * HD + d] * k_cache[j][h * HD + d];
                    sc[j] = s * inv_s;
                    if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j <= pos; ++j) acc += (sc[j] / sum) * v_cache[j][h * HD + d];
                    ao[h * HD + d] = acc;
                }
            }
            ref_matvec_f32(wo, D, D, ao.data(), o.data());
            for (int d = 0; d < D; ++d) x[d] += o[d];
            ink::rms_norm_row(x.data(), n_ff.data(), xn.data(), D, 1e-6f);
            std::vector<float> g(I), u(I), ffn(D);
            ref_matvec_f32(wg, I, D, xn.data(), g.data());
            ref_matvec_f32(wu, I, D, xn.data(), u.data());
            for (int i = 0; i < I; ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            ref_matvec_f32(wd, D, I, g.data(), ffn.data());
            for (int d = 0; d < D; ++d) x[d] += ffn[d];
            ink::rms_norm_row(x.data(), n_out.data(), xn.data(), D, 1e-6f);
            std::vector<float> logits(V);
            ref_matvec_f32(wh, V, D, xn.data(), logits.data());
            if (pos == 2) ref_logits_step2 = logits;
            if (pos == 3) ref_logits_step3 = logits;
        }

        int32_t ref_tok0 = static_cast<int32_t>(std::max_element(ref_logits_step2.begin(), ref_logits_step2.end()) - ref_logits_step2.begin());
        int32_t ref_tok1 = static_cast<int32_t>(std::max_element(ref_logits_step3.begin(), ref_logits_step3.end()) - ref_logits_step3.begin());
        EXPECT_EQ(got_tok0, ref_tok0);
        EXPECT_EQ(got_tok1, ref_tok1);
        for (int v = 0; v < V; ++v) {
            EXPECT_TRUE(std::fabs(got_logits0[v] - ref_logits_step2[v]) < 1e-3f);
            EXPECT_TRUE(std::fabs(got_logits1[v] - ref_logits_step3[v]) < 1e-3f);
        }
    }

    {
        const fs::path dir = base / "moe";
        fs::create_directories(dir, ec);
        const std::string cfg_json =
            "{\"model_type\":\"qwen3_7_moe\",\"hidden_size\":32,\"num_hidden_layers\":1,"
            "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"intermediate_size\":32,"
            "\"moe_intermediate_size\":32,\"num_experts\":2,\"num_experts_per_tok\":1,"
            "\"head_dim\":16,\"vocab_size\":32,\"max_position_embeddings\":64,"
            "\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"tie_word_embeddings\":true}";
        write_file_bytes(dir / "config.json", std::vector<uint8_t>(cfg_json.begin(), cfg_json.end()));

        std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
        std::map<std::string, std::string> bodies;

        const ink::FitqCodeSpec* spec4 = ink::fitq_code_by_name("t4");
        const size_t stride4 = static_cast<size_t>(ink::fitq_packedrow_stride_words(*spec4, D));
        parts["embed.weight"]["streams"] = make_u32_pattern_bytes(V * stride4, 901u);
        parts["embed.weight"]["scale"] = make_f16_scales_bytes(V, f32_to_f16_bits(0.125f));
        char c4[64];
        std::snprintf(c4, sizeof(c4), "%.17g", static_cast<double>(spec4->centre256) / 256.0);
        bodies["embed.weight"] =
            "\"L\":" + std::to_string(spec4->L) + ",\"V\":" + std::to_string(spec4->V) +
            ",\"centre\":" + std::string(c4) + ",\"code\":\"t4\",\"effort\":\"fast\",\"kS\":" +
            std::to_string(spec4->kS) + ",\"kind\":\"packedrow\",\"layer\":-1,\"role\":\"embedding\","
            "\"shape\":[32,32],\"unit\":0.0078125";

        std::vector<float> ones_f32(D, 1.0f);
        parts["model.norm.weight"]["data"] = make_f32_vec_bytes(ones_f32);
        bodies["model.norm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[32]";
        parts["layers.0.input_layernorm.weight"]["data"] = make_f32_vec_bytes(ones_f32);
        bodies["layers.0.input_layernorm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"role\":\"norms\",\"shape\":[32]";
        parts["layers.0.post_attention_layernorm.weight"]["data"] = make_f32_vec_bytes(ones_f32);
        bodies["layers.0.post_attention_layernorm.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"role\":\"norms\",\"shape\":[32]";

        add_packed_tensor(parts, bodies, "layers.0.self_attn.q_proj.weight", "t3", 0, "attn", D, D, 1u, "", 1u, 101u);
        add_packed_tensor(parts, bodies, "layers.0.self_attn.k_proj.weight", "t3", 0, "attn", D, D, 1u, "", 1u, 102u);
        add_packed_tensor(parts, bodies, "layers.0.self_attn.v_proj.weight", "t3", 0, "attn", D, D, 1u, "", 1u, 103u);
        add_packed_tensor(parts, bodies, "layers.0.self_attn.o_proj.weight", "t3", 0, "attn", D, D, 1u, "", 1u, 104u);

        std::vector<float> router_w(2 * D, 0.0f);
        for (int c = 0; c < D; ++c) { router_w[c] = 0.05f; router_w[D + c] = -0.02f; }
        parts["layers.0.mlp.gate.weight"]["data"] = make_f32_vec_bytes(router_w);
        bodies["layers.0.mlp.gate.weight"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"role\":\"router\",\"shape\":[2,32]";

        for (int e = 0; e < 2; ++e) {
            const std::string ep = "layers.0.mlp.experts." + std::to_string(e) + ".";
            add_packed_tensor(parts, bodies, ep + "gate_proj.weight", "t3", 0, "moe", I, D, 1u, "", 1u, 200u + e * 10u);
            add_packed_tensor(parts, bodies, ep + "up_proj.weight", "t4", 0, "moe", I, D, 1u, "", 1u, 201u + e * 10u);
            add_packed_tensor(parts, bodies, ep + "down_proj.weight", "t3", 0, "moe", D, I, 1u, "", 1u, 202u + e * 10u);
        }

        const auto fbytes = build_synthetic_fitq_bytes(parts, bodies);
        write_file_bytes(dir / "tiny_moe.fitq", fbytes);

        ink::GenericTransformerModel model;
        model.quiet = true;
        model.n_threads = 2;
        model.load(dir.string(), 64, 16, 1);
        EXPECT_TRUE(model.is_fitq());
        EXPECT_TRUE(model.layers[0].is_moe);
        const int32_t tok = 3;
        std::vector<float> moe_logits;
        model.forward_logits(&tok, 1, 0, moe_logits, 0);
        const int32_t out_tok = static_cast<int32_t>(std::max_element(moe_logits.begin(), moe_logits.end()) - moe_logits.begin());
        EXPECT_TRUE(out_tok >= 0 && out_tok < V);
        for (int v = 0; v < V; ++v) EXPECT_TRUE(std::isfinite(moe_logits[v]));
    }

    fs::remove_all(base, ec);
}

static void test_fitq_qwen4_detection_and_routing() {
    using namespace fitq_test;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec) / "warpgrid_fitq_qwen4_detect_test";
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    const std::string cfg_json =
        "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
        "\"model_type\":\"qwen4_moe\","
        "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,"
        "\"num_hidden_layers\":40,\"num_experts\":256,\"num_experts_per_tok\":8,"
        "\"vocab_size\":248320,\"max_position_embeddings\":1048576}}";
    write_file_bytes(base / "config.json", std::vector<uint8_t>(cfg_json.begin(), cfg_json.end()));

    std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
    std::map<std::string, std::string> bodies;
    std::vector<float> dummy(16, 1.0f);
    parts["dummy"]["data"] = make_f32_vec_bytes(dummy);
    bodies["dummy"] = "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norms\",\"shape\":[16]";
    write_file_bytes(base / "qwen4_test.fitq", build_synthetic_fitq_bytes(parts, bodies));

    const auto info = ink::detect_model_family(base.string());
    EXPECT_TRUE(info.family == ink::ModelFamily::Qwen4);
    EXPECT_TRUE(info.source == ink::ModelSource::Fitq);
    EXPECT_TRUE(!ink::routes_to_generic(info));
    EXPECT_TRUE(ink::Qwen4Config::is_qwen4_model_dir(base.string()));

    std::string found_fitq;
    EXPECT_TRUE(ink::qwen4_fitq_detect_dir(base.string(), found_fitq));
    EXPECT_TRUE(found_fitq.find("qwen4_test.fitq") != std::string::npos);

    fs::remove_all(base, ec);
}

static void test_fitq_qwen4_rot8192_mixed_storage_and_moe_ref() {
    using namespace fitq_test;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec) / "warpgrid_fitq_qwen4_storage_test";
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    std::map<std::string, std::map<std::string, std::vector<uint8_t>>> parts;
    std::map<std::string, std::string> bodies;

    const size_t N_hc = 16u;
    const size_t K_hc = 8192u;
    std::vector<uint32_t> hc_sin(K_hc / 32u, 0xA5A55A5Au);
    std::vector<uint8_t> hc_sin_bytes(hc_sin.size() * 4u);
    std::memcpy(hc_sin_bytes.data(), hc_sin.data(), hc_sin_bytes.size());
    parts["L0.in.hc_down"]["bits"] = hc_sin_bytes;
    bodies["L0.in.hc_down"] = "\"block\":8192,\"kind\":\"signs\",\"layer\":-1,\"n\":8192,\"role\":\"signs\",\"shape\":[8192]";

    std::vector<uint8_t> hc_u8(N_hc * K_hc);
    for (size_t i = 0; i < hc_u8.size(); ++i) hc_u8[i] = static_cast<uint8_t>(96u + (i * 13u) % 64u);
    parts["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]["u8"] = hc_u8;
    parts["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]["s_row"] =
        make_f16_scales_bytes(N_hc, f32_to_f16_bits(0.015625f));
    std::vector<uint32_t> hc_sout(1u, 0x0000A5A5u);
    std::vector<uint8_t> hc_sout_bytes(4u);
    std::memcpy(hc_sout_bytes.data(), hc_sout.data(), 4u);
    parts["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]["out_signs"] = hc_sout_bytes;
    bodies["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"] =
        "\"kind\":\"plain8\",\"layer\":0,\"role\":\"mixer\",\"rot_in\":8192,\"rot_out\":16,"
        "\"shape\":[16,8192],\"sign_in\":\"L0.in.hc_down\"";

    std::vector<uint8_t> emb_u8(4u * 16u);
    for (size_t i = 0; i < emb_u8.size(); ++i) emb_u8[i] = static_cast<uint8_t>(100u + i);
    parts["model.language_model.embed_tokens.weight"]["u8"] = emb_u8;
    parts["model.language_model.embed_tokens.weight"]["scale"] =
        make_f16_scales_bytes(4u, f32_to_f16_bits(0.25f));
    bodies["model.language_model.embed_tokens.weight"] =
        "\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[4,16]";

    const size_t D = 64u;
    const size_t I = 32u;
    const int E = 4;
    const char* gu_codes[4] = {"t2", "t2p5", "t3p5", "t4"};
    const char* dn_codes[4] = {"t3", "t4", "t5", "t6"};

    std::vector<uint32_t> gu_sin(D / 32u, 0x13579BDFu);
    std::vector<uint8_t> gu_sin_bytes(gu_sin.size() * 4u);
    std::memcpy(gu_sin_bytes.data(), gu_sin.data(), gu_sin_bytes.size());
    parts["L0.in.mlp.experts.gate_up"]["bits"] = gu_sin_bytes;
    bodies["L0.in.mlp.experts.gate_up"] = "\"block\":64,\"kind\":\"signs\",\"layer\":-1,\"n\":64,\"role\":\"signs\",\"shape\":[64]";

    for (int e = 0; e < E; ++e) {
        std::string gu_name, dn_name;
        ink::qwen4_fitq_resolve_expert_names(0, e, gu_name, dn_name);
        add_packed_tensor(parts, bodies, gu_name, gu_codes[e], 0, "experts", 2u * I, D, 64u, "L0.in.mlp.experts.gate_up", 32u, 1000u + static_cast<uint32_t>(e) * 17u);

        const std::string dn_sin_name = "L0.in.mlp.experts." + std::to_string(e) + ".down";
        std::vector<uint32_t> dn_sin(I / 32u, 0x2468ACE0u ^ static_cast<uint32_t>(e * 0x11111111u));
        std::vector<uint8_t> dn_sin_bytes(dn_sin.size() * 4u);
        std::memcpy(dn_sin_bytes.data(), dn_sin.data(), dn_sin_bytes.size());
        parts[dn_sin_name]["bits"] = dn_sin_bytes;
        bodies[dn_sin_name] = "\"block\":32,\"kind\":\"signs\",\"layer\":-1,\"n\":32,\"role\":\"signs\",\"shape\":[32]";

        add_packed_tensor(parts, bodies, dn_name, dn_codes[e], 0, "experts", D, I, 32u, dn_sin_name, 32u, 2000u + static_cast<uint32_t>(e) * 23u);
    }

    const fs::path fitq_path = base / "qwen4_mixed.fitq";
    write_file_bytes(fitq_path, build_synthetic_fitq_bytes(parts, bodies));

    ink::FitqFile ff;
    ff.open(fitq_path.string());
    EXPECT_TRUE(ff.has("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"));
    const auto& hc_meta = ff.info("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight");
    EXPECT_EQ(hc_meta.rot_in, 8192u);
    EXPECT_EQ(hc_meta.rot_out, 16u);

    std::vector<float> x_hc(K_hc);
    for (size_t i = 0; i < K_hc; ++i) x_hc[i] = static_cast<float>((static_cast<int>(i % 19u) - 9)) * 0.05f;
    std::vector<float> y_hc(N_hc, 0.0f);
    ff.linear_f32("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", x_hc.data(), y_hc.data());
    for (size_t i = 0; i < N_hc; ++i) EXPECT_TRUE(std::isfinite(y_hc[i]));

    int64_t rows[2] = {3, 1};
    uint16_t emb_bf16[32] = {};
    ink::qwen4_fitq_dequant_int8row_rows_to_bf16(ff, "model.language_model.embed_tokens.weight", rows, 2u, emb_bf16);
    for (size_t r = 0; r < 2u; ++r) {
        const int64_t src_row = rows[r];
        for (size_t c = 0; c < 16u; ++c) {
            const float want = 0.25f * static_cast<float>(static_cast<int>(emb_u8[static_cast<size_t>(src_row) * 16u + c]) - 128);
            const uint32_t bits = static_cast<uint32_t>(emb_bf16[r * 16u + c]) << 16u;
            float got = 0.0f;
            std::memcpy(&got, &bits, sizeof(float));
            EXPECT_TRUE(std::fabs(got - want) < 1e-2f);
        }
    }

    ink::Qwen4FitqPackedLayerExperts packed;
    ink::qwen4_fitq_pack_layer_experts(ff, 0, E, static_cast<int>(D), static_cast<int>(I), packed);
    EXPECT_EQ(packed.descs.size(), static_cast<size_t>(E));
    EXPECT_EQ(packed.gu_rot_in, 64u);
    EXPECT_EQ(packed.gu_rot_out, 32u);
    EXPECT_EQ(packed.dn_rot_in, 32u);
    EXPECT_EQ(packed.dn_rot_out, 32u);
    EXPECT_EQ(packed.descs[0].gu_code_id, 0u);
    EXPECT_EQ(packed.descs[1].gu_code_id, 1u);
    EXPECT_EQ(packed.descs[2].gu_code_id, 3u);
    EXPECT_EQ(packed.descs[3].gu_code_id, 4u);
    EXPECT_EQ(packed.descs[3].dn_code_id, 6u);

    std::vector<float> x_moe(2u * D);
    for (size_t i = 0; i < x_moe.size(); ++i) x_moe[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.1f;
    int32_t topk_ids[4] = {0, 3, 2, 1};
    float topk_w[4] = {0.6f, 0.4f, 0.7f, 0.3f};
    std::vector<float> y_moe(2u * D, 0.0f);
    ink::qwen4_fitq_moe_layer_ref_f32(packed, x_moe.data(), topk_ids, topk_w, 2u, 2u, y_moe.data());
    for (size_t i = 0; i < y_moe.size(); ++i) EXPECT_TRUE(std::isfinite(y_moe[i]));

    fs::remove_all(base, ec);
}

static void test_fitq_tiktoken_loader() {
    using namespace fitq_test;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec) / "warpgrid_fitq_tiktoken_test";
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    std::string tk;
    const char* b64[7] = {"SA==", "aQ==", "IQ==", "SGk=", "IA==", "dGhlcmU=", "IHRoZXJl"};
    for (int i = 0; i < 7; ++i) {
        tk += std::string(b64[i]) + " " + std::to_string(i) + "\n";
    }
    write_file_bytes(base / "tiktoken.model", std::vector<uint8_t>(tk.begin(), tk.end()));

    const std::string tcfg =
        "{\"added_tokens_decoder\":{"
        "\"248044\":{\"content\":\"<|endoftext|>\",\"special\":true},"
        "\"248045\":{\"content\":\"<|im_start|>\",\"special\":true},"
        "\"248046\":{\"content\":\"<|im_end|>\",\"special\":true}"
        "}}";
    write_file_bytes(base / "tokenizer_config.json", std::vector<uint8_t>(tcfg.begin(), tcfg.end()));

    ink::Tokenizer tok;
    tok.load_tiktoken((base / "tiktoken.model").string(), (base / "tokenizer_config.json").string());
    tok.select_qwen4_chat_template();
    EXPECT_EQ(tok.eos_id, 248046);
    EXPECT_EQ(tok.eos_alt_id, 248044);
    auto ids = tok.encode("<|im_start|>Hi there!<|im_end|>");
    EXPECT_TRUE(ids.size() >= 4u);
    EXPECT_EQ(ids.front(), 248045);
    EXPECT_EQ(ids.back(), 248046);
    std::string dec;
    for (int32_t id : ids) dec += tok.decode_token(id);
    EXPECT_TRUE(dec.find("Hi there!") != std::string::npos);

    fs::remove_all(base, ec);
}

namespace fitq2_test {

struct Fitq2Vec {
    const char* name;
    int code_id;
    uint32_t sum;
    uint32_t chk;
    uint8_t q8[8];
    uint32_t w4[4];
};

static inline std::vector<uint8_t> make_synthetic_safetensors_bytes(const std::string& header_json, size_t data_bytes = 64u) {
    std::vector<uint8_t> out(8u + header_json.size() + data_bytes, 0u);
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    for (int i = 0; i < 8; ++i) out[static_cast<size_t>(i)] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
    std::memcpy(out.data() + 8u, header_json.data(), header_json.size());
    return out;
}

static inline std::string sign_fitq2_manifest_json(const std::string& body_with_zero_sig) {
    const std::string zeros64(64u, '0');
    const std::string needle = "\"signature\":\"" + zeros64 + "\"";
    const size_t pos = body_with_zero_sig.find(needle);
    if (pos == std::string::npos) throw std::runtime_error("missing signature placeholder");
    const std::string sig = ink::fitq2::Fitq2Manifest::sha256_hex(body_with_zero_sig.data(), body_with_zero_sig.size());
    std::string out = body_with_zero_sig;
    out.replace(pos + 13u, 64u, sig);
    return out;
}

}

static void test_fitq2_code_table_and_descriptors() {
    using namespace ink::fitq2;
    EXPECT_EQ(kFitq2CodeCount, 16u);

    struct ExpectedCode {
        const char* name;
        int code_id;
        Family family;
        int V;
        int L;
        int kS;
        int fine_bits;
        int sc;
        int delta;
        float centre;
        uint32_t unit_bits;
        int coarse_words;
        int words;
    };

    const ExpectedCode expected[16] = {
        {"fq0p5",  20050, Family::v16_lin,  16, 32,  8, 0, 1, 0,   1.5f, 0x3F40BFF2u,  4,  4},
        {"fq0p75", 20075, Family::v16_tern, 16, 32, 12, 0, 1, 0,   1.0f, 0x3FA43882u,  6,  6},
        {"fq1",    20100, Family::u4_v8,     8, 32,  8, 0, 1, 0,   7.5f, 0x3E56958Au,  8,  8},
        {"fq1p25", 20125, Family::q2,        8, 32, 10, 0, 1, 0,  15.0f, 0x3E18AD25u, 10, 10},
        {"fq1p5",  20150, Family::q2,        8, 32, 12, 0, 1, 0,  15.0f, 0x3E19EED5u, 12, 12},
        {"fq1p75", 20175, Family::q2,        4, 32,  7, 0, 1, 0,  15.0f, 0x3E24ED9Bu, 14, 14},
        {"fq2",     2020, Family::q3,        4, 32,  8, 0, 1, 0,  22.5f, 0x3E004030u, 16, 16},
        {"fq2p5",  10325, Family::q3,        4, 32, 10, 0, 1, 0,  22.5f, 0x3E05617Au, 20, 20},
        {"fq3",     2030, Family::q2,        4, 32,  8, 1, 1, 8,  19.0f, 0x3E18A01Cu, 16, 24},
        {"fq3p5",  10235, Family::q2,        4, 24,  6, 2, 1, 4,  21.0f, 0x3E14F4B8u, 12, 28},
        {"fq4",        4, Family::q3,        4, 32,  8, 2, 1, 4,  28.5f, 0x3DF62ACFu, 16, 32},
        {"fq4p5",  10345, Family::q3,        4, 32, 10, 2, 1, 4,  28.5f, 0x3DFCE181u, 20, 36},
        {"fq5",     1035, Family::q3,        4, 32,  8, 3, 4, 7, 114.5f, 0x3D073D59u, 16, 40},
        {"fq5p5",  10355, Family::q3,        4, 24,  6, 4, 3, 4,  97.5f, 0x3D1DDC2Bu, 12, 44},
        {"fq6",     1046, Family::q4,        4, 32,  8, 4, 3, 4, 120.0f, 0x3D116618u, 16, 48},
        {"plain8",     8, Family::plain8,    0,  0,  0, 0, 1, 0, 128.0f, 0x3F800000u,  0,  0},
    };

    for (size_t i = 0; i < kFitq2CodeCount; ++i) {
        const auto& e = expected[i];
        const Fitq2CodeDesc* by_name = lookup_by_name(e.name);
        const Fitq2CodeDesc* by_id = lookup_by_id(e.code_id);
        EXPECT_TRUE(by_name != nullptr);
        EXPECT_TRUE(by_id != nullptr);
        EXPECT_EQ(by_name, by_id);
        EXPECT_EQ(by_name->code_id, e.code_id);
        EXPECT_TRUE(by_name->family == e.family);
        EXPECT_EQ(by_name->V, e.V);
        EXPECT_EQ(by_name->L, e.L);
        EXPECT_EQ(by_name->kS, e.kS);
        EXPECT_EQ(by_name->fine_bits, e.fine_bits);
        EXPECT_EQ(by_name->sc, e.sc);
        EXPECT_EQ(by_name->delta, e.delta);
        EXPECT_EQ(by_name->centre, e.centre);
        EXPECT_EQ(by_name->unit_bits, e.unit_bits);
        EXPECT_EQ(by_name->coarse_words(), e.coarse_words);
        EXPECT_EQ(by_name->words(), e.words);

        uint32_t got_unit_bits = 0u;
        const float uf = by_name->unit_f32();
        std::memcpy(&got_unit_bits, &uf, 4u);
        EXPECT_EQ(got_unit_bits, e.unit_bits);
    }

    EXPECT_TRUE(lookup_by_name("t4") == nullptr);
    EXPECT_TRUE(lookup_by_name("fq7") == nullptr);
    EXPECT_TRUE(lookup_by_name("") == nullptr);
    EXPECT_TRUE(lookup_by_id(99999) == nullptr);
    EXPECT_TRUE(lookup_by_id(-1) == nullptr);

    EXPECT_TRUE(is_valid_rotation(1u, 16u, false));
    EXPECT_TRUE(!is_valid_rotation(1u, 16u, true));
    EXPECT_TRUE(!is_valid_rotation(8u, 128u, true));
    EXPECT_TRUE(is_valid_rotation(128u, 256u, true));
    EXPECT_TRUE(!is_valid_rotation(128u, 192u, true));
    EXPECT_TRUE(!is_valid_rotation(192u, 384u, true));
    EXPECT_TRUE(is_valid_rotation(256u, 512u, true));
}

static void test_fitq2_decode_all_7_families_and_16_codes() {
    using namespace ink::fitq2;
    using namespace fitq2_test;

    uint32_t words[48];
    uint32_t st = 0x243F6A88u;
    for (int i = 0; i < 48; ++i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        words[i] = st;
    }

    const Fitq2Vec vecs[15] = {
        {"fq0p5",  20050, 394u,   48616u,  {0,3,3,1,3,3,2,0},             {0xBEC0BFF3u,0x3EC0BFF3u,0x3EC0BFF3u,0xBE007FF7u}},
        {"fq0p75", 20075, 252u,   32962u,  {1,1,1,0,2,1,0,0},             {0x00000000u,0x00000000u,0x00000000u,0xBEDAF603u}},
        {"fq1",    20100, 1979u,  255252u, {12,2,3,10,14,0,4,15},         {0x3EA0F028u,0xBEC4B3BFu,0xBEA0F028u,0x3E32D1F3u}},
        {"fq1p25", 20125, 3789u,  478595u, {11,16,27,8,6,13,11,15},       {0xBE4B9187u,0x3D4B9187u,0x3F18AD26u,0xBEB21F56u}},
        {"fq1p5",  20150, 3618u,  464033u, {29,12,4,5,13,19,19,16},       {0x3F3396A3u,0xBE19EED6u,0xBF0D1AEEu,0xBF004707u}},
        {"fq1p75", 20175, 3807u,  476423u, {13,30,12,20,11,8,25,21},      {0xBDDBE77Au,0x3F4E2902u,0xBE24ED9Bu,0x3E8970ACu}},
        {"fq2",     2020, 5902u,  739001u, {30,21,34,23,23,30,29,25},     {0x3EA0503Cu,0xBD804030u,0x3EF5D05Cu,0x3CAB0040u}},
        {"fq2p5",  10325, 5604u,  714958u, {13,33,25,34,9,15,19,20},      {0xBED32FACu,0x3EE96A96u,0x3DDE4D20u,0x3EFFA57Fu}},
        {"fq3",     2030, 4819u,  607487u, {34,14,21,19,14,23,22,21},     {0x3F3EC823u,0xBE7E602Fu,0x3DCB8026u,0x00000000u}},
        {"fq3p5",  10235, 5150u,  666827u, {26,22,13,22,22,13,14,35},     {0x3E784288u,0x3D469BA0u,0xBEC69BA0u,0x3D469BA0u}},
        {"fq4",        4, 7466u,  945769u, {34,29,34,31,31,34,37,29},     {0x3E61A73Eu,0x3CA41C8Au,0x3E61A73Eu,0x3DCD23ACu}},
        {"fq4p5",  10345, 7200u,  920450u, {13,37,33,34,21,23,19,24},     {0xBF2351A4u,0x3EB31FBCu,0x3E3DA922u,0x3E67CEB7u}},
        {"fq5",     1035, 29796u, 3779176u,{127,126,136,134,113,120,151,114},{0x3E0CDFE8u,0x3E019ACBu,0x3E724DEBu,0x3E5BC3B0u}},
        {"fq5p5",  10355, 24686u, 3199356u,{65,87,75,138,96,51,73,115},   {0xBED5C4D0u,0xBE0A20A6u,0xBE93FE68u,0x3F0531C4u}},
        {"fq6",     1046, 31495u, 3988565u,{138,87,152,138,131,159,155,113},{0x3E5A1924u,0xBEC7EC62u,0x3EC1DD76u,0x3E5A1924u}},
    };

    const float scale16[16] = {
        0.33333334f, 0.33333334f, 0.33333334f, 0.33333334f,
        0.33333334f, 0.33333334f, 0.33333334f, 0.33333334f,
        0.33333334f, 0.33333334f, 0.33333334f, 0.33333334f,
        0.33333334f, 0.33333334f, 0.33333334f, 0.33333334f
    };

    for (const auto& v : vecs) {
        const Fitq2CodeDesc c = lookup(v.code_id);
        EXPECT_EQ(std::string(c.name), std::string(v.name));

        uint8_t q[256] = {};
        decode_tile_u8(c, reinterpret_cast<const uint8_t*>(words), tile_bytes(c), q);

        uint32_t sum = 0u;
        uint32_t chk = 0u;
        for (int p = 0; p < 256; ++p) {
            sum += static_cast<uint32_t>(q[p]);
            chk += static_cast<uint32_t>(p + 1) * static_cast<uint32_t>(q[p]);
        }
        EXPECT_EQ(sum, v.sum);
        EXPECT_EQ(chk, v.chk);
        for (int i = 0; i < 8; ++i) EXPECT_EQ(q[i], v.q8[i]);

        std::vector<float> w_out(256u, 0.0f);
        reconstruct_rotated_f32(
            c, reinterpret_cast<const uint8_t*>(words), tile_bytes(c),
            scale16, 16u, 16u, 16u, w_out.data(), w_out.size(), 0.0f);
        for (int i = 0; i < 4; ++i) {
            uint32_t got_bits = 0u;
            std::memcpy(&got_bits, &w_out[static_cast<size_t>(i)], 4u);
            EXPECT_EQ(got_bits, v.w4[i]);
        }
    }

    const Fitq2CodeDesc plain = lookup("plain8");
    std::vector<uint8_t> plain_u8(32u * 48u);
    for (size_t i = 0; i < plain_u8.size(); ++i) plain_u8[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    std::vector<float> plain_s(32u, 0.25f);
    std::vector<float> plain_out(32u * 48u, 0.0f);
    reconstruct_rotated_f32(
        plain, plain_u8.data(), plain_u8.size(),
        plain_s.data(), plain_s.size(), 32u, 48u, plain_out.data(), plain_out.size(), 0.0f);
    for (size_t r = 0; r < 32u; ++r) {
        for (size_t col = 0; col < 48u; ++col) {
            const float want = (static_cast<float>(plain_u8[r * 48u + col]) - 128.0f) * 0.25f;
            EXPECT_EQ(plain_out[r * 48u + col], want);
        }
    }

    const Fitq2CodeDesc fq4 = lookup("fq4");
    const size_t N = 32u;
    const size_t K = 48u;
    const size_t tiles_n = N / 16u;
    const size_t tiles_k = K / 16u;
    const size_t tb = tile_bytes(fq4);
    std::vector<uint8_t> multi_streams(tiles_n * tiles_k * tb, 0u);
    for (size_t tile = 0; tile < tiles_n * tiles_k; ++tile) {
        uint32_t s = 0x10203040u + static_cast<uint32_t>(tile) * 0x9E3779B9u;
        for (int wi = 0; wi < fq4.words(); ++wi) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            std::memcpy(multi_streams.data() + tile * tb + static_cast<size_t>(wi) * 4u, &s, 4u);
        }
    }
    std::vector<uint8_t> multi_q(tiles_n * tiles_k * 256u, 0u);
    decode_tiles_u8(fq4, multi_streams.data(), multi_streams.size(), N, K, multi_q.data(), multi_q.size());

    std::vector<uint16_t> s_f16(N, 0x3800u);
    const float custom_unit = 0.25f;
    std::vector<float> multi_out(N * K, 0.0f);
    reconstruct_rotated_f32(
        fq4, multi_streams.data(), multi_streams.size(),
        s_f16.data(), s_f16.size(), N, K, multi_out.data(), multi_out.size(), custom_unit);

    for (size_t tk = 0; tk < tiles_k; ++tk) {
        for (size_t tn = 0; tn < tiles_n; ++tn) {
            const size_t tile = tk * tiles_n + tn;
            for (int p = 0; p < 256; ++p) {
                const size_t row = tn * 16u + static_cast<size_t>(p / 16);
                const size_t col = tk * 16u + static_cast<size_t>(p % 16);
                const uint8_t qv = multi_q[tile * 256u + static_cast<size_t>(p)];
                const float want = dequant_rotated_elem(qv, fq4.centre, custom_unit, 0.5f);
                EXPECT_EQ(multi_out[row * K + col], want);
            }
        }
    }

    const size_t R = 128u;
    std::vector<uint8_t> rot_streams(64u * tb, 0u);
    for (size_t i = 0; i < rot_streams.size(); ++i) rot_streams[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::vector<float> rot_scales(R, 0.125f);
    std::vector<uint32_t> sign_in(R / 32u, 0xA5A55A5Au);
    std::vector<uint32_t> out_signs(R / 32u, 0x3C3CC3C3u);
    std::vector<float> w_rot(R * R, 0.0f);
    std::vector<float> w_unrot(R * R, 0.0f);
    reconstruct_rotated_f32(fq4, rot_streams.data(), rot_streams.size(), rot_scales.data(), R, R, R, w_rot.data(), w_rot.size(), 0.0f);
    reconstruct_unrotated_f32(
        fq4, rot_streams.data(), rot_streams.size(), rot_scales.data(), R, R, R,
        128u, sign_in.data(), sign_in.size(), 128u, out_signs.data(), out_signs.size(),
        w_unrot.data(), w_unrot.size(), 0.0f);
    double diff_sq = 0.0;
    double norm_rot = 0.0;
    double norm_unrot = 0.0;
    for (size_t i = 0; i < R * R; ++i) {
        const double a = static_cast<double>(w_rot[i]);
        const double b = static_cast<double>(w_unrot[i]);
        norm_rot += a * a;
        norm_unrot += b * b;
        diff_sq += (a - b) * (a - b);
    }
    EXPECT_TRUE(diff_sq > 1e-3);
    EXPECT_TRUE(std::fabs(norm_rot - norm_unrot) / std::max(norm_rot, 1e-12) < 1e-5);
}

static void test_fitq2_manifest_parse_and_dir_detection() {
    using namespace ink::fitq2;
    using namespace fitq2_test;
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq2_test_" + std::to_string(getpid()));
    fs::remove_all(base, ec);
    const fs::path dir_v2 = base / "fitq2_model";
    const fs::path dir_v1 = base / "fitq1_model";
    const fs::path dir_v1_layers = base / "fitq1_layers_model";
    const fs::path dir_hf = base / "std_safetensors";
    const fs::path dir_wrong_fmt = base / "wrong_fmt";
    const fs::path dir_wrong_ver = base / "wrong_ver";
    fs::create_directories(dir_v2, ec);
    fs::create_directories(dir_v1, ec);
    fs::create_directories(dir_v1_layers / "layers", ec);
    fs::create_directories(dir_hf, ec);
    fs::create_directories(dir_wrong_fmt, ec);
    fs::create_directories(dir_wrong_ver, ec);

    const std::string hex64_a(64u, 'a');
    const std::string hex64_b(64u, 'b');
    const std::string hex64_c(64u, 'c');
    const std::string zeros64(64u, '0');

    const std::string manifest_raw_unsigned =
        "{"
        "\"format\":\"FITQ\","
        "\"version\":2,"
        "\"tile_order\":\"input_major\","
        "\"meta\":{"
            "\"a8_block_size\":128,"
            "\"activation_route\":\"int8_wmma\","
            "\"required_features\":[],"
            "\"signature\":\"" + zeros64 + "\","
            "\"shards\":[{"
                "\"file\":\"model-00001-of-00001.safetensors\","
                "\"bytes\":4096,"
                "\"data_offset\":256,"
                "\"sha256\":\"" + hex64_a + "\","
                "\"group\":\"weights\""
            "}],"
            "\"tensor_sha256\":{"
                "\"L0.in.proj\":\"" + hex64_b + "\","
                "\"layers.0.proj.weight\":\"" + hex64_b + "\","
                "\"lm_head.weight\":\"" + hex64_b + "\","
                "\"model.norm.weight\":\"" + hex64_b + "\","
                "\"model.scalar.weight\":\"" + hex64_b + "\""
            "},"
            "\"weights_sha256\":\"" + hex64_c + "\""
        "},"
        "\"tensors\":{"
            "\"L0.in.proj\":{"
                "\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"t0.bits\"},"
                "\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128"
            "},"
            "\"layers.0.proj.weight\":{"
                "\"kind\":\"packed\",\"shape\":[128,128],"
                "\"parts\":{\"streams\":\"t1.streams\",\"s_row\":\"t1.s_row\",\"out_signs\":\"t1.out_signs\"},"
                "\"shard\":0,\"layer\":0,\"role\":\"attn\","
                "\"code\":\"fq4\",\"unit\":0.125,\"effort\":\"e1\",\"tile_order\":\"input_major\","
                "\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"L0.in.proj\",\"a8_block_size\":128"
            "},"
            "\"lm_head.weight\":{"
                "\"kind\":\"plain8\",\"shape\":[128,128],"
                "\"parts\":{\"u8\":\"t2.u8\",\"s_row\":\"t2.s_row\"},"
                "\"shard\":0,\"layer\":-1,\"role\":\"head\","
                "\"rot_in\":128,\"rot_out\":1,\"sign_in\":\"L0.in.proj\""
            "},"
            "\"model.norm.weight\":{"
                "\"kind\":\"exact\",\"shape\":[128],"
                "\"parts\":{\"data\":\"t3.data\"},"
                "\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"BF16\""
            "},"
            "\"model.scalar.weight\":{"
                "\"kind\":\"exact\",\"shape\":[],"
                "\"parts\":{\"data\":\"t4.data\"},"
                "\"shard\":0,\"layer\":-1,\"role\":\"scalar\",\"dtype\":\"F32\""
            "}"
        "}"
        "}";

    const std::string manifest_signed = sign_fitq2_manifest_json(manifest_raw_unsigned);
    fitq_test::write_file_bytes(
        dir_v2 / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));

    const auto st_v2 = make_synthetic_safetensors_bytes(
        "{\"__metadata__\":{\"format\":\"fitq\",\"version\":\"2.0-dev\"}}");
    fitq_test::write_file_bytes(dir_v2 / "model-00001-of-00001.safetensors", st_v2);

    const Fitq2Manifest m = Fitq2Manifest::load(dir_v2.string(), true);
    EXPECT_EQ(m.format, "FITQ");
    EXPECT_EQ(m.version, 2);
    EXPECT_EQ(m.tile_order, "input_major");
    EXPECT_EQ(m.meta.a8_block_size, 128u);
    EXPECT_EQ(m.meta.activation_route, "int8_wmma");
    EXPECT_EQ(m.meta.shards.size(), 1u);
    EXPECT_EQ(m.meta.shards[0].file, "model-00001-of-00001.safetensors");
    EXPECT_EQ(m.tensors.size(), 5u);
    const auto& scalar = m.tensors.at("model.scalar.weight");
    EXPECT_TRUE(scalar.kind == Fitq2Kind::Exact);
    EXPECT_EQ(scalar.shape.size(), 0u);

    const auto& proj = m.tensors.at("layers.0.proj.weight");
    EXPECT_TRUE(proj.kind == Fitq2Kind::Packed);
    EXPECT_EQ(proj.code, "fq4");
    EXPECT_EQ(proj.code_id, 4);
    EXPECT_TRUE(proj.has_unit);
    EXPECT_EQ(proj.unit, 0.125f);
    EXPECT_EQ(proj.rot_in, 128u);
    EXPECT_EQ(proj.rot_out, 128u);
    EXPECT_TRUE(proj.has_sign_in);
    EXPECT_EQ(proj.sign_in, "L0.in.proj");
    EXPECT_EQ(proj.a8_block_size, 128u);
    EXPECT_EQ(proj.parts.at("streams"), "t1.streams");
    EXPECT_EQ(proj.parts.at("s_row"), "t1.s_row");
    EXPECT_EQ(proj.parts.at("out_signs"), "t1.out_signs");

    const auto& head = m.tensors.at("lm_head.weight");
    EXPECT_TRUE(head.kind == Fitq2Kind::Plain8);
    EXPECT_EQ(head.code_id, 8);
    EXPECT_EQ(head.rot_in, 128u);
    EXPECT_EQ(head.rot_out, 1u);

    const auto& norm = m.tensors.at("model.norm.weight");
    EXPECT_TRUE(norm.kind == Fitq2Kind::Exact);
    EXPECT_TRUE(norm.dtype == Fitq2Dtype::BF16);

    EXPECT_TRUE(ink::is_fitq2_model_dir(dir_v2.string()));

    fitq_test::write_file_bytes(dir_v1 / "model.fitq", { 'F', 'I', 'T', 'Q', 1, 0, 0, 0 });
    EXPECT_TRUE(!ink::is_fitq2_model_dir(dir_v1.string()));

    fitq_test::write_file_bytes(dir_v1_layers / "layers" / "layer_000.fitq", { 'F', 'I', 'T', 'Q', 1, 0, 0, 0 });
    EXPECT_TRUE(!ink::is_fitq2_model_dir(dir_v1_layers.string()));

    const auto st_hf = make_synthetic_safetensors_bytes(
        "{\"__metadata__\":{\"format\":\"pt\"}}");
    fitq_test::write_file_bytes(dir_hf / "model.safetensors", st_hf);
    EXPECT_TRUE(!ink::is_fitq2_model_dir(dir_hf.string()));

    fitq_test::write_file_bytes(
        dir_wrong_fmt / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));
    fitq_test::write_file_bytes(dir_wrong_fmt / "model.safetensors", st_hf);
    EXPECT_TRUE(!ink::is_fitq2_model_dir(dir_wrong_fmt.string()));

    fitq_test::write_file_bytes(
        dir_wrong_ver / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));
    const auto st_v1 = make_synthetic_safetensors_bytes(
        "{\"__metadata__\":{\"format\":\"fitq\",\"version\":\"1.0\"}}");
    fitq_test::write_file_bytes(dir_wrong_ver / "model.safetensors", st_v1);
    EXPECT_TRUE(!ink::is_fitq2_model_dir(dir_wrong_ver.string()));

    EXPECT_TRUE(!ink::is_fitq2_model_dir((base / "nonexistent_dir").string()));

    const fs::path dir_nested = base / "fitq2_nested";
    fs::create_directories(dir_nested / "weights", ec);
    const std::string nested_manifest =
        "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{\"shards\":[{\"file\":\"weights/shard0.safetensors\",\"bytes\":4096,\"data_offset\":256,\"sha256\":\"" + hex64_a + "\",\"group\":\"weights\"}],"
        "\"tensor_sha256\":{\"s\":\"" + hex64_b + "\"},\"weights_sha256\":\"" + hex64_c + "\"},"
        "\"tensors\":{\"s\":{\"kind\":\"exact\",\"shape\":[],\"parts\":{\"data\":\"d\"},\"shard\":0,\"layer\":-1,\"role\":\"scalar\",\"dtype\":\"F32\"}}}";
    fitq_test::write_file_bytes(
        dir_nested / "fitq_manifest.json",
        std::vector<uint8_t>(nested_manifest.begin(), nested_manifest.end()));
    fitq_test::write_file_bytes(dir_nested / "weights" / "shard0.safetensors", st_v2);
    EXPECT_TRUE(ink::is_fitq2_model_dir(dir_nested.string()));

    fs::remove_all(base, ec);
}

static void test_fitq2_malformed_and_bounds_rejection() {
    using namespace ink::fitq2;

    auto expect_throws = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        return threw;
    };

    EXPECT_TRUE(expect_throws([]() { (void)lookup(999999); }));
    EXPECT_TRUE(expect_throws([]() { (void)lookup("nonexistent_code"); }));

    const Fitq2CodeDesc fq4 = lookup("fq4");
    const Fitq2CodeDesc plain = lookup("plain8");
    uint8_t q[256] = {};
    uint8_t tiny[8] = {};
    EXPECT_TRUE(expect_throws([&]() { decode_tile_u8(fq4, tiny, sizeof(tiny), q); }));
    EXPECT_TRUE(expect_throws([&]() { decode_tile_u8(plain, tiny, sizeof(tiny), q); }));
    EXPECT_TRUE(expect_throws([&]() { decode_tile_u8(fq4, nullptr, tile_bytes(fq4), q); }));

    EXPECT_TRUE(expect_throws([&]() { (void)packed_stream_bytes(fq4, 15u, 16u); }));
    EXPECT_TRUE(expect_throws([&]() { (void)packed_stream_bytes(fq4, 0u, 16u); }));
    EXPECT_TRUE(expect_throws([&]() { (void)packed_stream_bytes(plain, 16u, 16u); }));
    EXPECT_TRUE(expect_throws([&]() {
        (void)packed_stream_bytes(fq4, static_cast<size_t>(1u) << 34, static_cast<size_t>(1u) << 34);
    }));

    std::vector<uint8_t> valid_tile(tile_bytes(fq4), 0u);
    std::vector<float> scales16(16u, 1.0f);
    std::vector<float> out256(256u, 0.0f);
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(fq4, valid_tile.data(), valid_tile.size() - 1u, scales16.data(), 16u, 16u, 16u, out256.data(), 256u, 0.0f);
    }));
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(fq4, valid_tile.data(), valid_tile.size(), scales16.data(), 15u, 16u, 16u, out256.data(), 256u, 0.0f);
    }));
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(fq4, valid_tile.data(), valid_tile.size(), scales16.data(), 16u, 16u, 16u, out256.data(), 255u, 0.0f);
    }));
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(fq4, valid_tile.data(), valid_tile.size(), scales16.data(), 16u, 16u, 16u, out256.data(), 256u, -1.0f);
    }));
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(fq4, valid_tile.data(), valid_tile.size(), scales16.data(), 16u, 16u, 16u, out256.data(), 256u, std::numeric_limits<float>::quiet_NaN());
    }));
    std::vector<uint8_t> plain256(256u, 128u);
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_rotated_f32(plain, plain256.data(), plain256.size(), scales16.data(), 16u, 16u, 16u, out256.data(), 256u, 0.5f);
    }));
    EXPECT_TRUE(expect_throws([&]() {
        reconstruct_unrotated_f32(fq4, valid_tile.data(), valid_tile.size(), scales16.data(), 16u, 16u, 16u, 1u, nullptr, 0u, 1u, nullptr, 0u, out256.data(), 255u, 0.0f);
    }));

    EXPECT_TRUE(expect_throws([]() { (void)Fitq2Manifest::parse_bytes("", 0u, false); }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string bad = "{\"format\":\"FITQ\",\"version\":1,\"tile_order\":\"input_major\",\"meta\":{},\"tensors\":{}}";
        (void)Fitq2Manifest::parse_bytes(bad.data(), bad.size(), false);
    }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string dup = "{\"format\":\"FITQ\",\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{},\"tensors\":{}}";
        (void)Fitq2Manifest::parse_bytes(dup.data(), dup.size(), false);
    }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string hex(64u, 'a');
        const std::string trav =
            "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
            "\"meta\":{\"shards\":[{\"file\":\"../evil.safetensors\",\"bytes\":100,\"data_offset\":16,\"sha256\":\"" + hex + "\",\"group\":\"g\"}],"
            "\"tensor_sha256\":{\"n\":\"" + hex + "\"},\"weights_sha256\":\"" + hex + "\"},"
            "\"tensors\":{\"n\":{\"kind\":\"exact\",\"shape\":[4],\"parts\":{\"data\":\"p\"},\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"F32\"}}}";
        (void)Fitq2Manifest::parse_bytes(trav.data(), trav.size(), false);
    }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string hex(64u, 'a');
        const std::string bad_rot =
            "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
            "\"meta\":{\"shards\":[{\"file\":\"s.safetensors\",\"bytes\":100,\"data_offset\":16,\"sha256\":\"" + hex + "\",\"group\":\"g\"}],"
            "\"tensor_sha256\":{\"s\":\"" + hex + "\"},\"weights_sha256\":\"" + hex + "\"},"
            "\"tensors\":{\"s\":{\"kind\":\"signs\",\"shape\":[8],\"parts\":{\"bits\":\"b\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":8,\"block\":8}}}";
        (void)Fitq2Manifest::parse_bytes(bad_rot.data(), bad_rot.size(), false);
    }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string hex(64u, 'a');
        const std::string bad_sig =
            "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
            "\"meta\":{\"signature\":\"" + hex + "\",\"shards\":[{\"file\":\"s.safetensors\",\"bytes\":100,\"data_offset\":16,\"sha256\":\"" + hex + "\",\"group\":\"g\"}],"
            "\"tensor_sha256\":{\"n\":\"" + hex + "\"},\"weights_sha256\":\"" + hex + "\"},"
            "\"tensors\":{\"n\":{\"kind\":\"exact\",\"shape\":[4],\"parts\":{\"data\":\"p\"},\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"F32\"}}}";
        (void)Fitq2Manifest::parse_bytes(bad_sig.data(), bad_sig.size(), true);
    }));
    EXPECT_TRUE(expect_throws([]() {
        const std::string hex(64u, 'a');
        const std::string bad_sign_on_exact =
            "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
            "\"meta\":{\"shards\":[{\"file\":\"s.safetensors\",\"bytes\":100,\"data_offset\":16,\"sha256\":\"" + hex + "\",\"group\":\"g\"}],"
            "\"tensor_sha256\":{\"s\":\"" + hex + "\",\"n\":\"" + hex + "\"},\"weights_sha256\":\"" + hex + "\"},"
            "\"tensors\":{"
                "\"s\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"b\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
                "\"n\":{\"kind\":\"exact\",\"shape\":[128],\"parts\":{\"data\":\"p\"},\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"F32\",\"sign_in\":\"s\"}"
            "}}";
        (void)Fitq2Manifest::parse_bytes(bad_sign_on_exact.data(), bad_sign_on_exact.size(), false);
    }));
}

namespace fitq2_loader_test {

struct StTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static inline std::vector<uint8_t> build_safetensors_shard(
    const std::vector<StTensorSpec>& specs) {
    std::vector<uint8_t> data;
    std::string hdr = "{\"__metadata__\":{\"format\":\"fitq\",\"version\":\"2.0-dev\"}";
    for (const auto& s : specs) {
        while ((data.size() & 7u) != 0u) data.push_back(0u);
        const size_t s0 = data.size();
        data.insert(data.end(), s.bytes.begin(), s.bytes.end());
        const size_t s1 = data.size();
        hdr += "," + json::escape_str(s.name) + ":{\"dtype\":" + json::escape_str(s.dtype) + ",\"shape\":[";
        for (size_t i = 0u; i < s.shape.size(); ++i) {
            if (i > 0u) hdr += ",";
            hdr += std::to_string(s.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(s0) + "," + std::to_string(s1) + "]}";
    }
    hdr += "}";
    std::vector<uint8_t> out;
    fitq_test::append_u64_le(out, static_cast<uint64_t>(hdr.size()));
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

static inline std::vector<uint8_t> u32_vec_to_bytes(const std::vector<uint32_t>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(uint32_t));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

static inline std::vector<uint8_t> u16_vec_to_bytes(const std::vector<uint16_t>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

static inline std::vector<uint8_t> f32_vec_to_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

}

static void test_fitq2_swar_decoder_parity_all_15_trellis_codes() {
    std::mt19937 rng(20261224u);
    for (size_t ci = 0u; ci < ink::fitq2::kFitq2CodeCount; ++ci) {
        const auto& desc = ink::fitq2::FITQ2_CODE_TABLE[ci];
        if (desc.family == ink::fitq2::Family::plain8) continue;
        const size_t nwords = static_cast<size_t>(desc.words());
        std::vector<uint32_t> tile_words(nwords);
        for (int trial = 0; trial < 8; ++trial) {
            for (size_t w = 0u; w < nwords; ++w) tile_words[w] = rng();
            uint8_t ref_q[256] = {};
            ink::fitq2::decode_tile_u8(
                desc,
                reinterpret_cast<const uint8_t*>(tile_words.data()),
                tile_words.size() * sizeof(uint32_t),
                ref_q);
            for (uint32_t step = 0u; step < 64u; ++step) {
                const uint32_t packed4 = ink::fitq2::swar_decode4_u8(desc, tile_words.data(), step);
                EXPECT_EQ(static_cast<uint8_t>(packed4 & 0xFFu), ref_q[step * 4u + 0u]);
                EXPECT_EQ(static_cast<uint8_t>((packed4 >> 8u) & 0xFFu), ref_q[step * 4u + 1u]);
                EXPECT_EQ(static_cast<uint8_t>((packed4 >> 16u) & 0xFFu), ref_q[step * 4u + 2u]);
                EXPECT_EQ(static_cast<uint8_t>((packed4 >> 24u) & 0xFFu), ref_q[step * 4u + 3u]);
            }
        }
    }
}

static void test_fitq2_store_multishard_and_expert_packing() {
    using namespace fitq2_loader_test;
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq2_store_test_" + std::to_string(getpid()));
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    std::mt19937 rng(7331u);
    const uint32_t D = 128u;
    const uint32_t inter = 128u;
    const uint32_t inter2 = 256u;

    std::vector<uint32_t> sign_d(D / 32u);
    for (uint32_t& x : sign_d) x = rng();
    std::vector<uint32_t> sign_i(inter / 32u);
    for (uint32_t& x : sign_i) x = rng();
    std::vector<uint32_t> sign_i2(inter2 / 32u);
    for (uint32_t& x : sign_i2) x = rng();

    const auto& c_gu0 = ink::fitq2::lookup("fq0p5");
    const auto& c_dn0 = ink::fitq2::lookup("fq0p75");
    const auto& c_gu1 = ink::fitq2::lookup("fq3p5");
    const auto& c_dn1 = ink::fitq2::lookup("fq6");

    auto rand_words = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t& x : v) x = rng();
        return v;
    };
    const auto gu0_st = rand_words((inter2 / 16u) * (D / 16u) * static_cast<size_t>(c_gu0.words()));
    const auto dn0_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn0.words()));
    const auto gu1_st = rand_words((inter2 / 16u) * (D / 16u) * static_cast<size_t>(c_gu1.words()));
    const auto dn1_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn1.words()));
    const std::vector<uint16_t> srow_i2(inter2, 0x3C00u);
    const std::vector<uint16_t> srow_d(D, 0x3C00u);
    const std::vector<float> exact_f32 = {1.0f, -2.5f, 0.25f, 4.0f};
    const std::vector<uint16_t> exact_f16 = {0x3C00u, 0xC000u, 0x3400u, 0x4400u};
    const std::vector<uint8_t> emb_u8 = {128u, 130u, 126u, 129u, 128u, 127u, 132u, 124u};
    const std::vector<uint16_t> emb_sc = {0x3C00u, 0x3800u};

    const auto shard0 = build_safetensors_shard({
        {"s_d.bits", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"s_i.bits", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(sign_i)},
        {"norm_f32.data", "F32", {4}, f32_vec_to_bytes(exact_f32)},
        {"norm_f16.data", "F16", {4}, u16_vec_to_bytes(exact_f16)},
        {"emb.u8", "U8", {2, 4}, emb_u8},
        {"emb.scale", "F16", {2}, u16_vec_to_bytes(emb_sc)},
    });
    const auto shard1 = build_safetensors_shard({
        {"e0_gu.streams", "U32", {static_cast<int64_t>(gu0_st.size())}, u32_vec_to_bytes(gu0_st)},
        {"e0_gu.s_row", "F16", {static_cast<int64_t>(inter2)}, u16_vec_to_bytes(srow_i2)},
        {"e0_gu.os", "U32", {static_cast<int64_t>(inter2 / 32u)}, u32_vec_to_bytes(sign_i2)},
        {"e0_dn.streams", "U32", {static_cast<int64_t>(dn0_st.size())}, u32_vec_to_bytes(dn0_st)},
        {"e0_dn.s_row", "F16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(srow_d)},
        {"e0_dn.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"e1_gu.streams", "U32", {static_cast<int64_t>(gu1_st.size())}, u32_vec_to_bytes(gu1_st)},
        {"e1_gu.s_row", "F16", {static_cast<int64_t>(inter2)}, u16_vec_to_bytes(srow_i2)},
        {"e1_gu.os", "U32", {static_cast<int64_t>(inter2 / 32u)}, u32_vec_to_bytes(sign_i2)},
        {"e1_dn.streams", "U32", {static_cast<int64_t>(dn1_st.size())}, u32_vec_to_bytes(dn1_st)},
        {"e1_dn.s_row", "F16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(srow_d)},
        {"e1_dn.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
    });
    fitq_test::write_file_bytes(base / "shard0.safetensors", shard0);
    fitq_test::write_file_bytes(base / "shard1.safetensors", shard1);

    const std::string hex0 = ink::fitq2::Fitq2Manifest::sha256_hex(shard0.data(), shard0.size());
    const std::string hex1 = ink::fitq2::Fitq2Manifest::sha256_hex(shard1.data(), shard1.size());
    const std::string zeros64(64u, '0');
    const std::string manifest_unsigned =
        "{"
        "\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{"
            "\"required_features\":[],"
            "\"signature\":\"" + zeros64 + "\","
            "\"shards\":["
                "{\"file\":\"shard0.safetensors\",\"bytes\":" + std::to_string(shard0.size()) + ",\"data_offset\":64,\"sha256\":\"" + hex0 + "\",\"group\":\"base\"},"
                "{\"file\":\"shard1.safetensors\",\"bytes\":" + std::to_string(shard1.size()) + ",\"data_offset\":64,\"sha256\":\"" + hex1 + "\",\"group\":\"experts\"}"
            "]"
        "},"
        "\"tensors\":{"
            "\"sign.d\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_d.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"sign.i\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_i.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"norm.f32\":{\"kind\":\"exact\",\"shape\":[4],\"parts\":{\"data\":\"norm_f32.data\"},\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"F32\"},"
            "\"norm.f16\":{\"kind\":\"exact\",\"shape\":[4],\"parts\":{\"data\":\"norm_f16.data\"},\"shard\":0,\"layer\":-1,\"role\":\"norms\",\"dtype\":\"F16\"},"
            "\"embed.weight\":{\"kind\":\"int8row\",\"shape\":[2,4],\"parts\":{\"u8\":\"emb.u8\",\"scale\":\"emb.scale\"},\"shard\":0,\"layer\":-1,\"role\":\"embed\"},"
            "\"model.language_model.layers.0.mlp.experts.0.gate_up\":{\"kind\":\"packed\",\"shape\":[256,128],\"parts\":{\"streams\":\"e0_gu.streams\",\"s_row\":\"e0_gu.s_row\",\"out_signs\":\"e0_gu.os\"},\"shard\":1,\"layer\":0,\"role\":\"moe\",\"code\":\"fq0p5\",\"unit\":0.75,\"unit_override\":0.5,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.0.down\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e0_dn.streams\",\"s_row\":\"e0_dn.s_row\",\"out_signs\":\"e0_dn.os\"},\"shard\":1,\"layer\":0,\"role\":\"moe\",\"code\":\"fq0p75\",\"unit\":1.25,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"},"
            "\"model.language_model.layers.0.mlp.experts.1.gate_up\":{\"kind\":\"packed\",\"shape\":[256,128],\"parts\":{\"streams\":\"e1_gu.streams\",\"s_row\":\"e1_gu.s_row\",\"out_signs\":\"e1_gu.os\"},\"shard\":1,\"layer\":0,\"role\":\"moe\",\"code\":\"fq3p5\",\"unit\":0.25,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.1.down\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e1_dn.streams\",\"s_row\":\"e1_dn.s_row\",\"out_signs\":\"e1_dn.os\"},\"shard\":1,\"layer\":0,\"role\":\"moe\",\"code\":\"fq6\",\"unit\":0.05,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"}"
        "}"
        "}";
    const std::string manifest_signed = fitq2_test::sign_fitq2_manifest_json(manifest_unsigned);
    fitq_test::write_file_bytes(
        base / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));

    EXPECT_TRUE(ink::is_fitq2_model_dir(base.string()));

    ink::fitq2::Fitq2Store store;
    store.open(base.string(), true, true);
    EXPECT_TRUE(store.has("norm.f32"));
    EXPECT_TRUE(store.has("norm.f16"));

    std::vector<uint16_t> bf16_a, bf16_b;
    store.read_exact_as_bf16("norm.f32", bf16_a);
    store.read_exact_as_bf16("norm.f16", bf16_b);
    EXPECT_EQ(bf16_a.size(), 4u);
    EXPECT_EQ(bf16_b.size(), 4u);
    EXPECT_EQ(bf16_a[0], ink::fitq_f32_to_bf16_rn(1.0f));
    EXPECT_EQ(bf16_b[1], ink::fitq_f32_to_bf16_rn(-2.0f));

    std::vector<float> f32_from_f16;
    store.read_exact_as_f32("norm.f16", f32_from_f16);
    EXPECT_EQ(f32_from_f16.size(), 4u);
    EXPECT_TRUE(std::fabs(f32_from_f16[2] - 0.25f) < 1e-6f);

    std::vector<uint16_t> emb_bf16(8u, 0u);
    const int64_t rows[2] = {0, 1};
    store.dequant_int8row_rows_to_bf16("embed.weight", rows, 2u, emb_bf16.data());
    EXPECT_EQ(emb_bf16[1], ink::fitq_f32_to_bf16_rn(2.0f));
    EXPECT_EQ(emb_bf16[6], ink::fitq_f32_to_bf16_rn(2.0f));

    ink::Qwen4FitqPackedLayerExperts packed;
    ink::fitq2::pack_layer_experts(
        store, 2, inter2, D, D, inter,
        [](int e, std::string& out_w1, std::string& out_w2) {
            ink::qwen4_fitq_resolve_expert_names(0, e, out_w1, out_w2);
        },
        packed);
    EXPECT_EQ(packed.descs.size(), 2u);
    EXPECT_EQ(packed.descs[0].gu_code_id, static_cast<uint32_t>(c_gu0.code_id));
    EXPECT_TRUE(std::fabs(packed.descs[0].gu_unit - 0.5f) < 1e-7f);
    EXPECT_EQ(packed.descs[0].dn_code_id, static_cast<uint32_t>(c_dn0.code_id));
    EXPECT_EQ(packed.descs[1].gu_code_id, static_cast<uint32_t>(c_gu1.code_id));
    EXPECT_EQ(packed.descs[1].dn_code_id, static_cast<uint32_t>(c_dn1.code_id));
    EXPECT_EQ(packed.gu_streams.size(), gu0_st.size() + gu1_st.size());
    EXPECT_EQ(packed.dn_streams.size(), dn0_st.size() + dn1_st.size());
    store.close();

    auto bad_shard0 = shard0;
    bad_shard0.back() ^= 0xFFu;
    fitq_test::write_file_bytes(base / "shard0.safetensors", bad_shard0);
    bool sha_rejected = false;
    try {
        ink::fitq2::Fitq2Store bad_store;
        bad_store.open(base.string(), true, true);
    } catch (...) {
        sha_rejected = true;
    }
    EXPECT_TRUE(sha_rejected);

    fs::remove_all(base, ec);
}

static void test_fitq2_cuda_helpers_and_tp_slicing() {
    using namespace ink::fitq2;
    for (size_t i = 0; i < kFitq2CodeCount; ++i) {
        EXPECT_EQ(code_index_by_id(FITQ2_CODE_TABLE[i].code_id), static_cast<int>(i));
    }
    EXPECT_EQ(code_index_by_id(999999), -1);

    EXPECT_TRUE(is_valid_rotation(16u, 4304u, true));
    EXPECT_TRUE(!is_valid_rotation(8u, 4304u, true));

    const Fitq2CodeDesc& desc = lookup("fq3p5");
    const size_t N = 256u;
    const size_t K = 256u;
    const size_t n_tiles = (N / 16u) * (K / 16u);
    std::vector<uint8_t> streams(n_tiles * tile_bytes(desc));
    uint32_t st = 0x13579BDFu;
    for (size_t i = 0; i < streams.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        streams[i] = static_cast<uint8_t>(st >> 24u);
    }
    std::vector<float> srow(N);
    for (size_t i = 0; i < N; ++i) srow[i] = 0.05f + 0.001f * static_cast<float>(i);
    std::vector<uint32_t> sin(K / 32u, 0xA5A55A5Au);
    std::vector<uint32_t> sout(N / 32u, 0x3C3CC3C3u);

    std::vector<float> full_w(N * K);
    reconstruct_unrotated_f32(
        desc, streams.data(), streams.size(), srow.data(), N, N, K,
        128u, sin.data(), sin.size(), 128u, sout.data(), sout.size(),
        full_w.data(), full_w.size(), 0.0f);

    std::vector<uint8_t> r0_st, r1_st;
    slice_packed_rows(desc, streams.data(), N, K, 0u, 128u, r0_st);
    slice_packed_rows(desc, streams.data(), N, K, 128u, 128u, r1_st);
    std::vector<float> w_r0(128u * K), w_r1(128u * K);
    reconstruct_unrotated_f32(
        desc, r0_st.data(), r0_st.size(), srow.data(), 128u, 128u, K,
        128u, sin.data(), sin.size(), 128u, sout.data(), 4u, w_r0.data(), w_r0.size(), 0.0f);
    reconstruct_unrotated_f32(
        desc, r1_st.data(), r1_st.size(), srow.data() + 128u, 128u, 128u, K,
        128u, sin.data(), sin.size(), 128u, sout.data() + 4u, 4u, w_r1.data(), w_r1.size(), 0.0f);
    for (size_t i = 0; i < 128u * K; ++i) {
        EXPECT_TRUE(std::fabs(w_r0[i] - full_w[i]) <= 1e-6f);
        EXPECT_TRUE(std::fabs(w_r1[i] - full_w[128u * K + i]) <= 1e-6f);
    }

    std::vector<uint8_t> c0_st, c1_st;
    slice_packed_cols(desc, streams.data(), N, K, 0u, 128u, c0_st);
    slice_packed_cols(desc, streams.data(), N, K, 128u, 128u, c1_st);
    std::vector<float> w_c0(N * 128u), w_c1(N * 128u);
    reconstruct_unrotated_f32(
        desc, c0_st.data(), c0_st.size(), srow.data(), N, N, 128u,
        128u, sin.data(), 4u, 128u, sout.data(), sout.size(), w_c0.data(), w_c0.size(), 0.0f);
    reconstruct_unrotated_f32(
        desc, c1_st.data(), c1_st.size(), srow.data(), N, N, 128u,
        128u, sin.data() + 4u, 4u, 128u, sout.data(), sout.size(), w_c1.data(), w_c1.size(), 0.0f);
    for (size_t r = 0; r < N; ++r) {
        for (size_t c = 0; c < 128u; ++c) {
            EXPECT_TRUE(std::fabs(w_c0[r * 128u + c] - full_w[r * K + c]) <= 1e-6f);
            EXPECT_TRUE(std::fabs(w_c1[r * 128u + c] - full_w[r * K + 128u + c]) <= 1e-6f);
        }
    }

    const std::vector<float> test_vals = {0.0f, -0.0f, 1.0f, -2.5f, 0.0005f, 0.123456f, 65504.0f, -123.75f};
    std::vector<uint8_t> f32_bytes(test_vals.size() * 4u);
    std::memcpy(f32_bytes.data(), test_vals.data(), f32_bytes.size());
    std::vector<uint16_t> out_f16(test_vals.size());
    convert_srow_to_f16("F32", f32_bytes.data(), f32_bytes.size(), out_f16.data(), test_vals.size());
    for (size_t i = 0; i < test_vals.size(); ++i) {
        const float rt = f16_to_f32(out_f16[i]);
        const float tol = std::max(1e-4f, std::fabs(test_vals[i]) * 1e-3f);
        EXPECT_TRUE(std::fabs(rt - test_vals[i]) <= tol);
    }
    std::vector<uint16_t> out_f16_copy(test_vals.size());
    convert_srow_to_f16("F16", reinterpret_cast<const uint8_t*>(out_f16.data()), out_f16.size() * 2u, out_f16_copy.data(), test_vals.size());
    EXPECT_TRUE(out_f16 == out_f16_copy);
    std::vector<uint16_t> bf16_vals(test_vals.size());
    for (size_t i = 0; i < test_vals.size(); ++i) {
        uint32_t u = 0u;
        std::memcpy(&u, &test_vals[i], 4u);
        bf16_vals[i] = static_cast<uint16_t>(u >> 16u);
    }
    std::vector<uint16_t> out_from_bf16(test_vals.size());
    convert_srow_to_f16("BF16", reinterpret_cast<const uint8_t*>(bf16_vals.data()), bf16_vals.size() * 2u, out_from_bf16.data(), test_vals.size());
    for (size_t i = 0; i < test_vals.size(); ++i) {
        const float rt = f16_to_f32(out_from_bf16[i]);
        const float tol = std::max(1e-3f, std::fabs(test_vals[i]) * 2e-2f);
        EXPECT_TRUE(std::fabs(rt - test_vals[i]) <= tol);
    }
    bool srow_mismatch_threw = false;
    try {
        convert_srow_to_f16("F32", f32_bytes.data(), f32_bytes.size() - 4u, out_f16.data(), test_vals.size());
    } catch (const std::exception&) {
        srow_mismatch_threw = true;
    }
    EXPECT_TRUE(srow_mismatch_threw);
}

static void test_fitq2_store_srow_f32_and_bf16_conversion() {
    using namespace fitq2_loader_test;
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq2_srow_f32_test_" + std::to_string(getpid()));
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    std::mt19937 rng(9001u);
    const uint32_t D = 128u;
    const uint32_t inter = 128u;
    const uint32_t inter2 = 256u;

    std::vector<uint32_t> sign_d(D / 32u);
    for (uint32_t& x : sign_d) x = rng();
    std::vector<uint32_t> sign_i(inter / 32u);
    for (uint32_t& x : sign_i) x = rng();
    std::vector<uint32_t> sign_i2(inter2 / 32u);
    for (uint32_t& x : sign_i2) x = rng();

    const auto& c_dense = ink::fitq2::lookup("fq2");
    const auto& c_gu0 = ink::fitq2::lookup("fq0p5");
    const auto& c_dn0 = ink::fitq2::lookup("fq0p75");
    const auto& c_gu1 = ink::fitq2::lookup("fq3p5");
    const auto& c_dn1 = ink::fitq2::lookup("fq6");

    auto rand_words = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t& x : v) x = rng();
        return v;
    };
    const auto dense_st = rand_words((D / 16u) * (D / 16u) * static_cast<size_t>(c_dense.words()));
    const std::vector<uint8_t> plain_u8(static_cast<size_t>(D) * static_cast<size_t>(D), 129u);
    const auto gu0_st = rand_words((inter2 / 16u) * (D / 16u) * static_cast<size_t>(c_gu0.words()));
    const auto dn0_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn0.words()));
    const auto gu1_st = rand_words((inter2 / 16u) * (D / 16u) * static_cast<size_t>(c_gu1.words()));
    const auto dn1_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn1.words()));

    std::vector<float> dense_srow_f32(D);
    std::vector<uint16_t> dense_srow_bf16(D);
    std::vector<uint16_t> dense_srow_f16(D);
    for (uint32_t i = 0; i < D; ++i) {
        const float v = (static_cast<float>(static_cast<int>(i) - 64) * 0.03125f) + 0.125f;
        dense_srow_f32[i] = v;
        dense_srow_bf16[i] = ink::fitq2::f32_to_bf16_rn(v);
        dense_srow_f16[i] = ink::fitq2::f32_to_f16(v);
    }

    std::vector<float> e0_gu_srow_f32(inter2);
    for (uint32_t i = 0; i < inter2; ++i) {
        e0_gu_srow_f32[i] = 0.01f * static_cast<float>(i + 1u);
    }
    std::vector<float> e0_dn_srow_f32(D);
    for (uint32_t i = 0; i < D; ++i) {
        e0_dn_srow_f32[i] = -0.02f * static_cast<float>(i + 1u);
    }
    std::vector<uint16_t> e1_gu_srow_bf16(inter2);
    for (uint32_t i = 0; i < inter2; ++i) {
        e1_gu_srow_bf16[i] = ink::fitq2::f32_to_bf16_rn(0.05f * static_cast<float>(i + 1u));
    }
    std::vector<uint16_t> e1_dn_srow_bf16(D);
    for (uint32_t i = 0; i < D; ++i) {
        e1_dn_srow_bf16[i] = ink::fitq2::f32_to_bf16_rn(-0.04f * static_cast<float>(i + 1u));
    }

    const auto shard0 = build_safetensors_shard({
        {"s_d.bits", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"s_i.bits", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(sign_i)},
        {"dense_f32.streams", "U32", {static_cast<int64_t>(dense_st.size())}, u32_vec_to_bytes(dense_st)},
        {"dense_f32.s_row", "F32", {static_cast<int64_t>(D)}, f32_vec_to_bytes(dense_srow_f32)},
        {"dense_f32.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"dense_bf16.u8", "U8", {static_cast<int64_t>(D), static_cast<int64_t>(D)}, plain_u8},
        {"dense_bf16.s_row", "BF16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(dense_srow_bf16)},
        {"dense_bf16.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"dense_f16.streams", "U32", {static_cast<int64_t>(dense_st.size())}, u32_vec_to_bytes(dense_st)},
        {"dense_f16.s_row", "F16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(dense_srow_f16)},
        {"dense_f16.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"e0_gu.streams", "U32", {static_cast<int64_t>(gu0_st.size())}, u32_vec_to_bytes(gu0_st)},
        {"e0_gu.s_row", "F32", {static_cast<int64_t>(inter2)}, f32_vec_to_bytes(e0_gu_srow_f32)},
        {"e0_gu.os", "U32", {static_cast<int64_t>(inter2 / 32u)}, u32_vec_to_bytes(sign_i2)},
        {"e0_dn.streams", "U32", {static_cast<int64_t>(dn0_st.size())}, u32_vec_to_bytes(dn0_st)},
        {"e0_dn.s_row", "F32", {static_cast<int64_t>(D)}, f32_vec_to_bytes(e0_dn_srow_f32)},
        {"e0_dn.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"e1_gu.streams", "U32", {static_cast<int64_t>(gu1_st.size())}, u32_vec_to_bytes(gu1_st)},
        {"e1_gu.s_row", "BF16", {static_cast<int64_t>(inter2)}, u16_vec_to_bytes(e1_gu_srow_bf16)},
        {"e1_gu.os", "U32", {static_cast<int64_t>(inter2 / 32u)}, u32_vec_to_bytes(sign_i2)},
        {"e1_dn.streams", "U32", {static_cast<int64_t>(dn1_st.size())}, u32_vec_to_bytes(dn1_st)},
        {"e1_dn.s_row", "BF16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(e1_dn_srow_bf16)},
        {"e1_dn.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
    });
    fitq_test::write_file_bytes(base / "shard0.safetensors", shard0);

    const std::string hex0 = ink::fitq2::Fitq2Manifest::sha256_hex(shard0.data(), shard0.size());
    const std::string zeros64(64u, '0');
    const std::string manifest_unsigned =
        "{"
        "\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{"
            "\"required_features\":[],"
            "\"signature\":\"" + zeros64 + "\","
            "\"shards\":["
                "{\"file\":\"shard0.safetensors\",\"bytes\":" + std::to_string(shard0.size()) + ",\"data_offset\":64,\"sha256\":\"" + hex0 + "\",\"group\":\"base\"}"
            "]"
        "},"
        "\"tensors\":{"
            "\"sign.d\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_d.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"sign.i\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_i.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"dense.f32\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"dense_f32.streams\",\"s_row\":\"dense_f32.s_row\",\"out_signs\":\"dense_f32.os\"},\"shard\":0,\"layer\":0,\"role\":\"attn\",\"code\":\"fq2\",\"unit\":0.125,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"dense.bf16\":{\"kind\":\"plain8\",\"shape\":[128,128],\"parts\":{\"u8\":\"dense_bf16.u8\",\"s_row\":\"dense_bf16.s_row\",\"out_signs\":\"dense_bf16.os\"},\"shard\":0,\"layer\":0,\"role\":\"attn\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"dense.f16\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"dense_f16.streams\",\"s_row\":\"dense_f16.s_row\",\"out_signs\":\"dense_f16.os\"},\"shard\":0,\"layer\":0,\"role\":\"attn\",\"code\":\"fq2\",\"unit\":0.125,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.0.gate_up\":{\"kind\":\"packed\",\"shape\":[256,128],\"parts\":{\"streams\":\"e0_gu.streams\",\"s_row\":\"e0_gu.s_row\",\"out_signs\":\"e0_gu.os\"},\"shard\":0,\"layer\":0,\"role\":\"moe\",\"code\":\"fq0p5\",\"unit\":0.75,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.0.down\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e0_dn.streams\",\"s_row\":\"e0_dn.s_row\",\"out_signs\":\"e0_dn.os\"},\"shard\":0,\"layer\":0,\"role\":\"moe\",\"code\":\"fq0p75\",\"unit\":1.25,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"},"
            "\"model.language_model.layers.0.mlp.experts.1.gate_up\":{\"kind\":\"packed\",\"shape\":[256,128],\"parts\":{\"streams\":\"e1_gu.streams\",\"s_row\":\"e1_gu.s_row\",\"out_signs\":\"e1_gu.os\"},\"shard\":0,\"layer\":0,\"role\":\"moe\",\"code\":\"fq3p5\",\"unit\":0.25,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.1.down\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e1_dn.streams\",\"s_row\":\"e1_dn.s_row\",\"out_signs\":\"e1_dn.os\"},\"shard\":0,\"layer\":0,\"role\":\"moe\",\"code\":\"fq6\",\"unit\":0.05,\"effort\":\"e1\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"}"
        "}"
        "}";
    const std::string manifest_signed = fitq2_test::sign_fitq2_manifest_json(manifest_unsigned);
    fitq_test::write_file_bytes(
        base / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));

    ink::fitq2::Fitq2Store store;
    store.open(base.string(), true, true);

    std::vector<uint16_t> got_f32(D, 0u);
    store.read_srow_as_f16("dense.f32", got_f32.data(), D);
    for (uint32_t i = 0; i < D; ++i) {
        EXPECT_EQ(got_f32[i], ink::fitq2::f32_to_f16(dense_srow_f32[i]));
    }

    std::vector<uint16_t> got_bf16(D, 0u);
    store.read_srow_as_f16("dense.bf16", got_bf16.data(), D);
    for (uint32_t i = 0; i < D; ++i) {
        EXPECT_EQ(got_bf16[i], ink::fitq2::f32_to_f16(ink::fitq2::bf16_to_f32(dense_srow_bf16[i])));
    }

    std::vector<uint16_t> got_f16(D, 0u);
    store.read_srow_as_f16("dense.f16", got_f16.data(), D);
    EXPECT_TRUE(got_f16 == dense_srow_f16);

    bool wrong_count_threw = false;
    try {
        std::vector<uint16_t> bad(D / 2u, 0u);
        store.read_srow_as_f16("dense.f32", bad.data(), D / 2u);
    } catch (const std::exception&) {
        wrong_count_threw = true;
    }
    EXPECT_TRUE(wrong_count_threw);

    ink::Qwen4FitqPackedLayerExperts packed;
    ink::fitq2::pack_layer_experts(
        store, 2, inter2, D, D, inter,
        [](int e, std::string& out_w1, std::string& out_w2) {
            ink::qwen4_fitq_resolve_expert_names(0, e, out_w1, out_w2);
        },
        packed);
    EXPECT_EQ(packed.gu_srow.size(), static_cast<size_t>(2u * inter2));
    EXPECT_EQ(packed.dn_srow.size(), static_cast<size_t>(2u * D));
    for (uint32_t i = 0; i < inter2; ++i) {
        EXPECT_EQ(packed.gu_srow[i], ink::fitq2::f32_to_f16(e0_gu_srow_f32[i]));
        EXPECT_EQ(packed.gu_srow[inter2 + i], ink::fitq2::f32_to_f16(ink::fitq2::bf16_to_f32(e1_gu_srow_bf16[i])));
    }
    for (uint32_t i = 0; i < D; ++i) {
        EXPECT_EQ(packed.dn_srow[i], ink::fitq2::f32_to_f16(e0_dn_srow_f32[i]));
        EXPECT_EQ(packed.dn_srow[D + i], ink::fitq2::f32_to_f16(ink::fitq2::bf16_to_f32(e1_dn_srow_bf16[i])));
    }

    store.close();
    fs::remove_all(base, ec);
}

static void test_fitq2_split_expert_packing_and_fp8_ple() {
    using namespace fitq2_loader_test;
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path base = fs::temp_directory_path() / ("warpgrid_fitq2_split_exp_test_" + std::to_string(getpid()));
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    std::mt19937 rng(424242u);
    const uint32_t D = 128u;
    const uint32_t inter = 128u;
    const uint32_t inter2 = 256u;

    std::vector<uint32_t> sign_d(D / 32u);
    for (uint32_t& x : sign_d) x = rng();
    std::vector<uint32_t> sign_i(inter / 32u);
    for (uint32_t& x : sign_i) x = rng();
    std::vector<uint32_t> os_g0(inter / 32u), os_u0(inter / 32u), os_d0(D / 32u);
    std::vector<uint32_t> os_g1(inter / 32u), os_u1(inter / 32u), os_d1(D / 32u);
    for (uint32_t& x : os_g0) x = rng();
    for (uint32_t& x : os_u0) x = rng();
    for (uint32_t& x : os_d0) x = rng();
    for (uint32_t& x : os_g1) x = rng();
    for (uint32_t& x : os_u1) x = rng();
    for (uint32_t& x : os_d1) x = rng();

    const auto& c_gu0 = ink::fitq2::lookup("fq3");
    const auto& c_dn0 = ink::fitq2::lookup("fq3p5");
    const auto& c_gu1 = ink::fitq2::lookup("fq2p5");
    const auto& c_dn1 = ink::fitq2::lookup("fq4");

    auto rand_words = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t& x : v) x = rng();
        return v;
    };
    const auto g0_st = rand_words((inter / 16u) * (D / 16u) * static_cast<size_t>(c_gu0.words()));
    const auto u0_st = rand_words((inter / 16u) * (D / 16u) * static_cast<size_t>(c_gu0.words()));
    const auto d0_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn0.words()));
    const auto g1_st = rand_words((inter / 16u) * (D / 16u) * static_cast<size_t>(c_gu1.words()));
    const auto u1_st = rand_words((inter / 16u) * (D / 16u) * static_cast<size_t>(c_gu1.words()));
    const auto d1_st = rand_words((D / 16u) * (inter / 16u) * static_cast<size_t>(c_dn1.words()));

    std::vector<uint16_t> srow_g0(inter), srow_u0(inter), srow_d0(D);
    std::vector<uint16_t> srow_g1(inter), srow_u1(inter), srow_d1(D);
    for (uint32_t i = 0; i < inter; ++i) {
        srow_g0[i] = ink::fitq2::f32_to_f16(0.05f + 0.001f * static_cast<float>(i));
        srow_u0[i] = ink::fitq2::f32_to_f16(0.08f + 0.001f * static_cast<float>(i));
        srow_g1[i] = ink::fitq2::f32_to_f16(0.04f + 0.001f * static_cast<float>(i));
        srow_u1[i] = ink::fitq2::f32_to_f16(0.06f + 0.001f * static_cast<float>(i));
    }
    for (uint32_t i = 0; i < D; ++i) {
        srow_d0[i] = ink::fitq2::f32_to_f16(0.07f + 0.001f * static_cast<float>(i));
        srow_d1[i] = ink::fitq2::f32_to_f16(0.09f + 0.001f * static_cast<float>(i));
    }

    const uint32_t ple_rows = 8u;
    std::vector<uint8_t> ple_fp8(ple_rows * 128u);
    for (size_t i = 0; i < ple_fp8.size(); ++i) {
        const uint8_t candidates[4] = {0x38u, 0x40u, 0xB8u, 0x3Cu};
        ple_fp8[i] = candidates[(i * 7u + 3u) & 3u];
    }
    const std::vector<float> ple_scale = {0.5f};

    const auto shard0 = build_safetensors_shard({
        {"s_d.bits", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(sign_d)},
        {"s_i.bits", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(sign_i)},
        {"e0_g.st", "U32", {static_cast<int64_t>(g0_st.size())}, u32_vec_to_bytes(g0_st)},
        {"e0_g.sr", "F16", {static_cast<int64_t>(inter)}, u16_vec_to_bytes(srow_g0)},
        {"e0_g.os", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(os_g0)},
        {"e0_u.st", "U32", {static_cast<int64_t>(u0_st.size())}, u32_vec_to_bytes(u0_st)},
        {"e0_u.sr", "F16", {static_cast<int64_t>(inter)}, u16_vec_to_bytes(srow_u0)},
        {"e0_u.os", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(os_u0)},
        {"e0_d.st", "U32", {static_cast<int64_t>(d0_st.size())}, u32_vec_to_bytes(d0_st)},
        {"e0_d.sr", "F16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(srow_d0)},
        {"e0_d.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(os_d0)},
        {"e1_g.st", "U32", {static_cast<int64_t>(g1_st.size())}, u32_vec_to_bytes(g1_st)},
        {"e1_g.sr", "F16", {static_cast<int64_t>(inter)}, u16_vec_to_bytes(srow_g1)},
        {"e1_g.os", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(os_g1)},
        {"e1_u.st", "U32", {static_cast<int64_t>(u1_st.size())}, u32_vec_to_bytes(u1_st)},
        {"e1_u.sr", "F16", {static_cast<int64_t>(inter)}, u16_vec_to_bytes(srow_u1)},
        {"e1_u.os", "U32", {static_cast<int64_t>(inter / 32u)}, u32_vec_to_bytes(os_u1)},
        {"e1_d.st", "U32", {static_cast<int64_t>(d1_st.size())}, u32_vec_to_bytes(d1_st)},
        {"e1_d.sr", "F16", {static_cast<int64_t>(D)}, u16_vec_to_bytes(srow_d1)},
        {"e1_d.os", "U32", {static_cast<int64_t>(D / 32u)}, u32_vec_to_bytes(os_d1)},
        {"ple_sh0.data", "F8_E4M3", {static_cast<int64_t>(ple_rows), 128}, ple_fp8},
        {"ple_sc.data", "F32", {1}, f32_vec_to_bytes(ple_scale)},
    });
    fitq_test::write_file_bytes(base / "shard0.safetensors", shard0);

    const std::string hex0 = ink::fitq2::Fitq2Manifest::sha256_hex(shard0.data(), shard0.size());
    const std::string zeros64(64u, '0');
    const std::string manifest_unsigned =
        "{"
        "\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{"
            "\"required_features\":[],"
            "\"signature\":\"" + zeros64 + "\","
            "\"shards\":["
                "{\"file\":\"shard0.safetensors\",\"bytes\":" + std::to_string(shard0.size()) + ",\"data_offset\":64,\"sha256\":\"" + hex0 + "\",\"group\":\"base\"}"
            "]"
        "},"
        "\"tensors\":{"
            "\"sign.d\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_d.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"sign.i\":{\"kind\":\"signs\",\"shape\":[128],\"parts\":{\"bits\":\"s_i.bits\"},\"shard\":0,\"layer\":0,\"role\":\"signs\",\"n\":128,\"block\":128},"
            "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e0_g.st\",\"s_row\":\"e0_g.sr\",\"out_signs\":\"e0_g.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq3\",\"unit\":0.15,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e0_u.st\",\"s_row\":\"e0_u.sr\",\"out_signs\":\"e0_u.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq3\",\"unit\":0.15,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e0_d.st\",\"s_row\":\"e0_d.sr\",\"out_signs\":\"e0_d.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq3p5\",\"unit\":0.14,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"},"
            "\"model.language_model.layers.0.mlp.experts.1.gate_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e1_g.st\",\"s_row\":\"e1_g.sr\",\"out_signs\":\"e1_g.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq2p5\",\"unit\":0.25,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.1.up_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e1_u.st\",\"s_row\":\"e1_u.sr\",\"out_signs\":\"e1_u.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq2p5\",\"unit\":0.5,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.d\"},"
            "\"model.language_model.layers.0.mlp.experts.1.down_proj.weight\":{\"kind\":\"packed\",\"shape\":[128,128],\"parts\":{\"streams\":\"e1_d.st\",\"s_row\":\"e1_d.sr\",\"out_signs\":\"e1_d.os\"},\"shard\":0,\"layer\":0,\"role\":\"expert\",\"code\":\"fq4\",\"unit\":0.12,\"effort\":\"default\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":128,\"sign_in\":\"sign.i\"},"
            "\"ple.shard_0\":{\"kind\":\"exact\",\"shape\":[8,128],\"parts\":{\"data\":\"ple_sh0.data\"},\"shard\":0,\"layer\":1,\"role\":\"ple\",\"dtype\":\"F8_E4M3\"},"
            "\"ple.weight_scale\":{\"kind\":\"exact\",\"shape\":[1],\"parts\":{\"data\":\"ple_sc.data\"},\"shard\":0,\"layer\":1,\"role\":\"ple\",\"dtype\":\"F32\"}"
        "}"
        "}";
    const std::string manifest_signed = fitq2_test::sign_fitq2_manifest_json(manifest_unsigned);
    fitq_test::write_file_bytes(
        base / "fitq_manifest.json",
        std::vector<uint8_t>(manifest_signed.begin(), manifest_signed.end()));

    ink::fitq2::Fitq2Store store;
    store.open(base.string(), true, true);

    ink::Qwen4FitqPackedLayerExperts packed_dense;
    ink::fitq2::qwen4_fitq2_pack_layer_experts(store, 0, 2, static_cast<int>(D), static_cast<int>(inter), packed_dense);
    EXPECT_EQ(packed_dense.descs.size(), 2u);
    EXPECT_EQ(packed_dense.gu_streams.size(), g0_st.size() + u0_st.size() + g1_st.size() + u1_st.size());
    EXPECT_EQ(packed_dense.dn_streams.size(), d0_st.size() + d1_st.size());
    EXPECT_EQ(packed_dense.descs[0].gu_code_id, ink::fitq2::code_idx_from_id(c_gu0.code_id));
    EXPECT_EQ(packed_dense.descs[1].gu_code_id, ink::fitq2::code_idx_from_id(c_gu1.code_id));

    ink::Qwen4FitqPackedLayerExperts packed_raw;
    ink::fitq2::qwen4_fitq2_pack_layer_experts(store, 0, 2, static_cast<int>(D), static_cast<int>(inter), packed_raw, false);
    EXPECT_EQ(packed_raw.descs[0].gu_code_id, static_cast<uint32_t>(c_gu0.code_id));
    EXPECT_EQ(packed_raw.descs[1].gu_code_id, static_cast<uint32_t>(c_gu1.code_id));

    auto verify_expert_gu = [&](int e, const ink::fitq2::Fitq2CodeDesc& desc,
                                const std::vector<uint32_t>& g_st, const std::vector<uint16_t>& g_sr, const std::vector<uint32_t>& g_os, float g_unit,
                                const std::vector<uint32_t>& u_st, const std::vector<uint16_t>& u_sr, const std::vector<uint32_t>& u_os, float u_unit) {
        std::vector<float> g_srf(inter), u_srf(inter), gu_srf(inter2);
        for (uint32_t i = 0; i < inter; ++i) {
            g_srf[i] = ink::fitq2::f16_to_f32(g_sr[i]);
            u_srf[i] = ink::fitq2::f16_to_f32(u_sr[i]);
        }
        const auto& d = packed_dense.descs[static_cast<size_t>(e)];
        for (uint32_t i = 0; i < inter2; ++i) {
            gu_srf[i] = ink::fitq2::f16_to_f32(packed_dense.gu_srow[d.gu_srow_off + i]);
        }
        std::vector<float> wg(inter * D), wu(inter * D), wgu(inter2 * D);
        ink::fitq2::reconstruct_unrotated_f32(
            desc, reinterpret_cast<const uint8_t*>(g_st.data()), g_st.size() * 4u,
            g_srf.data(), inter, inter, D, 128u, sign_d.data(), sign_d.size(), 128u, g_os.data(), g_os.size(),
            wg.data(), wg.size(), g_unit);
        ink::fitq2::reconstruct_unrotated_f32(
            desc, reinterpret_cast<const uint8_t*>(u_st.data()), u_st.size() * 4u,
            u_srf.data(), inter, inter, D, 128u, sign_d.data(), sign_d.size(), 128u, u_os.data(), u_os.size(),
            wu.data(), wu.size(), u_unit);
        const size_t gu_bytes = ink::fitq2::packed_stream_bytes(desc, inter2, D);
        ink::fitq2::reconstruct_unrotated_f32(
            desc, reinterpret_cast<const uint8_t*>(packed_dense.gu_streams.data() + d.gu_streams_off), gu_bytes,
            gu_srf.data(), inter2, inter2, D, 128u, packed_dense.gu_in_signs.data(), packed_dense.gu_in_signs.size(),
            128u, packed_dense.gu_out_signs.data() + d.gu_osigns_off, inter2 / 32u,
            wgu.data(), wgu.size(), d.gu_unit);
        for (size_t i = 0; i < wg.size(); ++i) {
            EXPECT_TRUE(std::fabs(wgu[i] - wg[i]) <= 1e-4f);
            EXPECT_TRUE(std::fabs(wgu[wg.size() + i] - wu[i]) <= 1e-3f);
        }
    };
    verify_expert_gu(0, c_gu0, g0_st, srow_g0, os_g0, 0.15f, u0_st, srow_u0, os_u0, 0.15f);
    verify_expert_gu(1, c_gu1, g1_st, srow_g1, os_g1, 0.25f, u1_st, srow_u1, os_u1, 0.5f);

    std::vector<uint16_t> ple_out(2048u, 0u);
    const std::vector<std::string> ple_shards = {"ple.shard_0"};
    const int64_t mult[3] = {1000003LL, -7046029254386353131LL, 2654435761LL};
    int64_t head_vs[16];
    int64_t head_off[16];
    for (int h = 0; h < 16; ++h) {
        head_vs[h] = 8;
        head_off[h] = 0;
    }
    const int32_t tok_hist[2] = {10, 20};
    const int32_t toks[1] = {30};
    ink::fitq2::ple_lookup_bf16(
        store, ple_shards, 8, mult, head_vs, head_off, 0, tok_hist, toks, 1u, ple_out.data(), 0.5f);
    for (int h = 0; h < 16; ++h) {
        uint64_t mixed_u = (static_cast<uint64_t>(30) * static_cast<uint64_t>(mult[0])) ^
                           (static_cast<uint64_t>(20) * static_cast<uint64_t>(mult[1]));
        if (h >= 8) mixed_u ^= (static_cast<uint64_t>(10) * static_cast<uint64_t>(mult[2]));
        int64_t r = static_cast<int64_t>(mixed_u) % 8;
        if (r < 0) r += 8;
        for (int c = 0; c < 128; ++c) {
            const float expected = ink::fitq_f8_e4m3_to_f32(ple_fp8[static_cast<size_t>(r) * 128u + static_cast<size_t>(c)]) * 0.5f;
            EXPECT_EQ(ple_out[static_cast<size_t>(h) * 128u + static_cast<size_t>(c)], ink::fitq2::f32_to_bf16_rn(expected));
        }
    }

    store.close();
    fs::remove_all(base, ec);
}
