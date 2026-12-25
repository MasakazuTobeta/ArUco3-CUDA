// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "triorb_codes.hpp"

namespace aruco3cuda::triorb {
inline constexpr char kName[] = "DICT_TRIORB_512";
inline constexpr int kCorrectionBits = 1;

// Canonical row-major payloads, bit zero at top left. See docs/dictionaries.md.
inline constexpr std::array<std::uint64_t, 512> kCodes = {
        0x82c496ad5ULL, 0x595bf6b51ULL, 0xb5223b959ULL, 0xb96a5ca5aULL, 0xead5a3ab5ULL,
        0xada64cc8dULL, 0xd1138bd66ULL, 0x8b5269ca6ULL, 0x66e35d8e4ULL, 0x6f5aa6589ULL,
        0x25d9876a5ULL, 0x4652ad3b0ULL, 0xb94ea244dULL, 0x552294b76ULL, 0x74ac45d8eULL,
        0xa957cb4c5ULL, 0x99d933991ULL, 0xeccc972adULL, 0xb5683d48eULL, 0x27650dcf2ULL,
        0x563995946ULL, 0x8ecc0ed8dULL, 0x81169766aULL, 0xcdd88c372ULL, 0xb9ccda939ULL,
        0xc5285494eULL, 0x52bb2a47cULL, 0xc8d0d3359ULL, 0xe76a1a350ULL, 0x972385ab1ULL,
        0x26ad67b99ULL, 0xd5eb758d1ULL, 0x8d9e835a9ULL, 0x1cdc986e4ULL, 0xd6a2adc76ULL,
        0x3e56f32b5ULL, 0x9d4ce4891ULL, 0x34a50b456ULL, 0x8d1584ad6ULL, 0x4e57548cdULL,
        0x6a4973b6aULL, 0x8554b66adULL, 0x56d0d5b63ULL, 0x522abdd88ULL, 0x12a681a9dULL,
        0x18946aa73ULL, 0xad43bbca9ULL, 0x276070a4eULL, 0x76dab22ccULL, 0x44cefdb72ULL,
        0x84ac48db9ULL, 0xf93967276ULL, 0x2adcbed48ULL, 0x8a9d6d2b7ULL, 0x894e4ada1ULL,
        0x4ed41252dULL, 0x5636ac64eULL, 0xbd3f16894ULL, 0x7aa72666fULL, 0x664a9cae9ULL,
        0x62a64b573ULL, 0x5e1ca58d5ULL, 0x2f2757a66ULL, 0xadc98b44aULL, 0xd2a914722ULL,
        0x72a371312ULL, 0xb6a63485aULL, 0xf6acae699ULL, 0x6ed67f50aULL, 0x85d78ad59ULL,
        0xda5634ab7ULL, 0x7894a86dcULL, 0x7ab13a851ULL, 0xd5ab9daa6ULL, 0x9a15126e4ULL,
        0x3adc2a591ULL, 0x95b301c8fULL, 0xa665e6795ULL, 0xc6a0bbd0aULL, 0xc999b84a9ULL,
        0x44a62d692ULL, 0x6a5fb227bULL, 0x991216b67ULL, 0x5eaf542a6ULL, 0xa9d94d7a6ULL,
        0x525d9aa64ULL, 0x68c59f95aULL, 0x5998bf66aULL, 0xcea961395ULL, 0xb19b9d2d5ULL,
        0xb1b12bd7aULL, 0x4cd0e56a6ULL, 0xa9d604ceaULL, 0xa1d2e457eULL, 0x6a62534cdULL,
        0x1f226264aULL, 0x81a376273ULL, 0xa4ec958c4ULL, 0xc4a472c6cULL, 0x19bb0eb72ULL,
        0x46265f942ULL, 0x37685f8a1ULL, 0xe76b0b589ULL, 0xad6b676ccULL, 0x52304bd19ULL,
        0x8d4b7254aULL, 0xaf5725546ULL, 0x2523e158aULL, 0x4a295f766ULL, 0x56b78b761ULL,
        0x389cd9daaULL, 0x489f8dad1ULL, 0xb5d6b5cc9ULL, 0xea941c8d7ULL, 0x9b634ec46ULL,
        0xf89d2672aULL, 0xf2dc8d4e0ULL, 0x42c0f3b56ULL, 0xd8961454bULL, 0x10e45ca93ULL,
        0x9ea456966ULL, 0xed63702bdULL, 0xbad46e478ULL, 0x3557b96a6ULL, 0x276e0344aULL,
        0x1ea705892ULL, 0xa5a769896ULL, 0x76a16a738ULL, 0x3a165aa84ULL, 0x95e890b9dULL,
        0xe626c55a2ULL, 0x899564789ULL, 0x7e4ccb51cULL, 0x591b53b36ULL, 0x42e670a8cULL,
        0x9d56eac63ULL, 0xf1a99a46cULL, 0xd0b3559b5ULL, 0xb7655eb4cULL, 0x44ef2ad38ULL,
        0x3b5b8dc5eULL, 0x2d37158a9ULL, 0x7352b5912ULL, 0x50d680b53ULL, 0xd959d38dcULL,
        0xd742f2a42ULL, 0xd92a64b9dULL, 0x372df42e3ULL, 0x295c4a44bULL, 0x6a586e8dcULL,
        0xc4ee754aeULL, 0x2a5654933ULL, 0x853969d0bULL, 0x7139aec4aULL, 0x8f4219b7aULL,
        0x332332569ULL, 0x5e6851aabULL, 0xc8cab6560ULL, 0x86356247aULL, 0x299a97b42ULL,
        0x05dab044eULL, 0xd4a219923ULL, 0x0998b6395ULL, 0x6e11a6675ULL, 0xb320db52dULL,
        0x7e989ed2bULL, 0xeb52f2d2bULL, 0x2b453ab58ULL, 0xd4b2e2524ULL, 0xd4e59530bULL,
        0x1913b4ce8ULL, 0xadc0cbd24ULL, 0x52617acadULL, 0xa5ccee684ULL, 0x3564e14edULL,
        0x92ed4f256ULL, 0xa1caf2b2eULL, 0xb9577dd88ULL, 0x6e969daa5ULL, 0x3b1bfbd09ULL,
        0xc4e8d7953ULL, 0x9667aa370ULL, 0x8ecdec572ULL, 0xfed5a055eULL, 0x12d4f644eULL,
        0xb14eaf799ULL, 0x62c6e891bULL, 0x5e5196b5cULL, 0x26e72ea56ULL, 0x2d410c6ecULL,
        0x7624abb1dULL, 0x46ad4e559ULL, 0x7223ead55ULL, 0x28ed5b4a1ULL, 0x7b231d4a5ULL,
        0x5ccea645aULL, 0xade871a9bULL, 0xa56bcf3b1ULL, 0xdcccd4da9ULL, 0xd0ae52a42ULL,
        0x7913b132aULL, 0xa1355e863ULL, 0x4eda644bdULL, 0xa9317b8d5ULL, 0x109dbd4a3ULL,
        0x5b4a9b846ULL, 0x5613b3b11ULL, 0xf09d987a5ULL, 0x61626bc42ULL, 0x915c8b72eULL,
        0x76653230eULL, 0xd71a92b1eULL, 0x451aada9fULL, 0x04ec7e850ULL, 0x5b6a61481ULL,
        0x6d686e66fULL, 0x65e8d4ccbULL, 0xa725a6d2aULL, 0x72bea4af0ULL, 0x5a2b16865ULL,
        0x26b565752ULL, 0x3b5cc7d2bULL, 0x7693b4adbULL, 0x976b42315ULL, 0x0a16edcc3ULL,
        0x5a5f1b979ULL, 0x553b61456ULL, 0xc6abdc99dULL, 0x4646d3769ULL, 0x6d42f5342ULL,
        0x96a62acfdULL, 0x95be4244cULL, 0x91a3d44a7ULL, 0x40d4ba859ULL, 0x4da90c49dULL,
        0x1162456e3ULL, 0x85e75b8edULL, 0xba9751b9bULL, 0x2894ee745ULL, 0x523d7ed4cULL,
        0x252ab82d5ULL, 0xe666dab07ULL, 0x6dd93356bULL, 0x3e646f376ULL, 0xa995b3a5aULL,
        0xb32b95953ULL, 0x62598c48eULL, 0x7ea112589ULL, 0xc8ac6a772ULL, 0xbde35ab30ULL,
        0xa6e5c850aULL, 0xb16c6b85eULL, 0xead6c3d4dULL, 0x9ad72a85eULL, 0xdf625d996ULL,
        0x9a54e7684ULL, 0x70c4eb8d4ULL, 0x40ed5e985ULL, 0xde55a3727ULL, 0x38dcbb370ULL,
        0xccdd3424aULL, 0xfa646b799ULL, 0x822573346ULL, 0xe9d94a271ULL, 0x7ac08d356ULL,
        0x6a4d4dd84ULL, 0x1959af6d4ULL, 0xa4adfe257ULL, 0x56690da90ULL, 0x3644f6a5bULL,
        0xfa44b524aULL, 0x7a1d0bd47ULL, 0xc891e3b32ULL, 0x1cbd3c356ULL, 0xd8ccd537eULL,
        0xeacdaeb54ULL, 0x0c9dbb524ULL, 0x7a199f872ULL, 0x8dd0462b5ULL, 0x9123cf352ULL,
        0x276126643ULL, 0x37258f333ULL, 0x44e99b316ULL, 0x60d594bb1ULL, 0x46918ed12ULL,
        0x66b102c6bULL, 0xc958baab4ULL, 0x0b532ccd5ULL, 0x5558fbb12ULL, 0x78e473b51ULL,
        0xc291ab656ULL, 0x49489687aULL, 0x8d15abb71ULL, 0x37158ea9dULL, 0x5e2153b04ULL,
        0x46e0e6251ULL, 0x5a597a330ULL, 0xce557d6e4ULL, 0x89410b55dULL, 0x18dd5b927ULL,
        0x72a1add03ULL, 0xde657b44aULL, 0x4cd1ca95fULL, 0x621dbddadULL, 0x41d99534eULL,
        0x76e99eb70ULL, 0x52d8e4713ULL, 0x4a594344eULL, 0x41139ea5eULL, 0x6e392bd58ULL,
        0xbdc0de76aULL, 0x5ac8f7bb1ULL, 0xd4ecaf532ULL, 0x9dc0fd95bULL, 0x4e4d0b4d5ULL,
        0x3915f4aa5ULL, 0xb1d8ca456ULL, 0xc148ad913ULL, 0xcad9e56c8ULL, 0x5ce04eb54ULL,
        0x9995ef45eULL, 0xb910f2b1fULL, 0xb1a1d4b46ULL, 0xbd1b9ea69ULL, 0xb599a5b73ULL,
        0xcdd81ec4eULL, 0xfcad5f852ULL, 0x76b1c9a72ULL, 0x56d5bccc8ULL, 0xe9c937a46ULL,
        0x7229c350aULL, 0xa9d162c48ULL, 0xccc96a681ULL, 0xa73122a54ULL, 0x62a92ccc4ULL,
        0xb9d0d42deULL, 0xfd18b4a66ULL, 0x2f436d65aULL, 0x376453343ULL, 0x7a90562a1ULL,
        0x5ad1e9b98ULL, 0xd6b9ee660ULL, 0xd4a12251fULL, 0xae9dbcb91ULL, 0x39999baacULL,
        0x38d51faf5ULL, 0x5238e5d6bULL, 0x6e2129646ULL, 0x6e91b5d4aULL, 0xa1518e47bULL,
        0x14addeb6dULL, 0x11388d276ULL, 0x7e58d53b6ULL, 0x3b6066a50ULL, 0x665083cccULL,
        0x7dd9aa726ULL, 0x5a5def742ULL, 0x7248a646fULL, 0x4ac9ddb0bULL, 0x2750c8956ULL,
        0x2945b272bULL, 0x3f313bb17ULL, 0x4119a9723ULL, 0x49199ad0cULL, 0x96652576aULL,
        0xe89ddb944ULL, 0x0a556fdb1ULL, 0x7aa145ad1ULL, 0x16e41bae4ULL, 0xea452e4bdULL,
        0xee357a726ULL, 0xc6bd7d523ULL, 0x99647fa94ULL, 0x52409d8f4ULL, 0xa2644fb5bULL,
        0x3b10dc50aULL, 0xcd591529dULL, 0x0ebd2e894ULL, 0x7661f92d4ULL, 0x423513359ULL,
        0x5c9193276ULL, 0x40a917b7aULL, 0x5230152f3ULL, 0xb9644a550ULL, 0x38b56ba9cULL,
        0x21b91fb81ULL, 0x5ed9abcb4ULL, 0x66b93f2d5ULL, 0x95212c956ULL, 0xdca07789dULL,
        0xb1bd7f312ULL, 0x52a8b2b2eULL, 0x7a5caeb33ULL, 0xd8e066769ULL, 0x8199ac6c2ULL,
        0x5661b4aa6ULL, 0x992d1b957ULL, 0x89696eb74ULL, 0x3951eb76dULL, 0xfd18ad689ULL,
        0x622169ab7ULL, 0x6ec0495a2ULL, 0x48e1685b5ULL, 0xf5394bb5cULL, 0xa519b3d48ULL,
        0xf244ead72ULL, 0x2f395d994ULL, 0x37291cb2aULL, 0x12bd8fd91ULL, 0x5ad46d78fULL,
        0x62e054999ULL, 0xc5198a591ULL, 0xe9295791bULL, 0x95b1d78acULL, 0xd0b1c3a99ULL,
        0xc4a1148ffULL, 0x5890cb554ULL, 0xab50a9642ULL, 0x54bdf527aULL, 0xccb90b76dULL,
        0xf12893342ULL, 0x9910ea4acULL, 0xbb51ec4c9ULL, 0xc7239f56bULL, 0x2b10e56dfULL,
        0x8d5d2e541ULL, 0x3951a55beULL, 0x6e53cd4e7ULL, 0x55681d97bULL, 0x7ac4bbc89ULL,
        0xd2b0f225aULL, 0x9db141bb6ULL, 0x52b1dd7a7ULL, 0x7e558e585ULL, 0x62488f5b9ULL,
        0x78d512348ULL, 0xaf4103722ULL, 0x3520ee470ULL, 0x4e48e32f4ULL, 0x4a21446edULL,
        0xc6e832aa5ULL, 0xe8950e55cULL, 0xaf606ab1dULL, 0xa748d2299ULL, 0x9535fa565ULL,
        0x6e4846d0aULL, 0x91b079297ULL, 0x1dc8f42adULL, 0x5a312558aULL, 0xa8d4de489ULL,
        0x64a57d4c8ULL, 0xc4e19a9b1ULL, 0x35a972d4eULL, 0x05235e975ULL, 0xeaa51c6e0ULL,
        0x595811353ULL, 0x16654ad14ULL, 0x68ad0ca76ULL, 0x9d3b2f74aULL, 0x593911d6aULL,
        0x01685e569ULL, 0x91a0a26d5ULL, 0x656813d0cULL, 0x2dc83635aULL, 0x7230dea46ULL,
        0x492939998ULL, 0xad3153308ULL, 0x15eb5db88ULL, 0x5238a22b5ULL, 0x15e98bd00ULL,
        0xb9297634dULL, 0x52a8acadfULL, 0x4d13ad442ULL, 0x1655957a1ULL, 0x2550c2da9ULL,
        0x99c08cc9cULL, 0x621992b0bULL, 0xb161442d5ULL, 0xf9d84bd0fULL, 0xbb102dcb1ULL,
        0x25653acccULL, 0x8d311a878ULL, 0x35b8dd7acULL, 0x6158edc76ULL, 0xa91dbf48cULL,
        0x7d48d252fULL, 0x8d211a395ULL, 0x8dc56fcf4ULL, 0x8a545eb7cULL, 0x2b616c52bULL,
        0x8d49cec6dULL, 0x11e96f462ULL, 0x992843d49ULL, 0xb1e94ed5dULL, 0x1a44da564ULL,
        0x4cd4cfc95ULL, 0xf4e49ad49ULL, 0xe158d74edULL, 0xedb95b8a9ULL, 0x372d8ed45ULL,
        0x5519946a2ULL, 0x85a1fcad0ULL, 0x4e485e971ULL, 0xd0b1f16ecULL, 0x95e03a5adULL,
        0x6a411daaeULL, 0x7240b2371ULL, 0xb1159d87eULL, 0x19a96f7b9ULL, 0x7cb5156e7ULL,
        0x3ebd756a8ULL, 0x54e42ec84ULL,
};

/// Describe one Arc payload grid and its canonical codes in ID order.
/// Ownership: name and codes refer to immutable static storage.
/// Synchronization: no synchronization is required.
/// Example input: the 6x6 family.
/// Example output: a descriptor with 512 codes.
struct Family {
    const char* name_;
    int bits_;
    int count_;
    const std::uint64_t* codes_;
};

inline constexpr std::array<Family, 3> kFamilies{{
        {"DICT_TRIORB_ARC_5X5", 5, static_cast<int>(kCodes5.size()), kCodes5.data()},
        {"DICT_TRIORB_ARC_6X6", 6, static_cast<int>(kCodes.size()), kCodes.data()},
        {"DICT_TRIORB_ARC_7X7", 7, static_cast<int>(kCodes7.size()), kCodes7.data()},
}};

/// Resolve a canonical Arc name or the legacy 6x6 alias.
/// @param name Exact dictionary name, borrowed for the call.
/// @return Matching family or nullptr if the name is unknown.
/// Ownership: returned pointer refers to immutable static storage.
/// Synchronization: synchronous host lookup.
/// Example input: DICT_TRIORB_512.
/// Example output: the DICT_TRIORB_ARC_6X6 descriptor.
inline constexpr const Family* find_family(std::string_view name) {
    // Preserve the original name for printed 6x6 tags without enumerating it twice.
    if (name == kName)
        return &kFamilies[1];
    for (const auto& family : kFamilies) {
        if (name == family.name_)
            return &family;
    }
    return nullptr;
}
}  // namespace aruco3cuda::triorb
