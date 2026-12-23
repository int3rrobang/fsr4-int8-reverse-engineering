#include "../../vega_dot4_fix.hlsli"
// SPDX-License-Identifier: MIT
// Reimplemented FSR 4.1.1 kernel: semantics reconstructed from the AMD 4.1.1
// provider (Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll,
// SHA-256 d0dcccc74a43c44ba435b7a369b456e0970d8a4464e4bd683119b374f2c9fb46,
// MIT-licensed per FidelityFX-SDK docs/license.md) and validated byte-exact
// against the AMD container. See README.md and docs/evidence411/.
// Copyright (C) 2025 Advanced Micro Devices, Inc. (upstream implementation)
// Copyright (C) 2026 int3rrobang (reimplementation)
//
// Parameterized over resolution class: -DFULL_K=1 (1080), 2 (2160), 4 (4320).
#include "full_layout.hlsli"
#if FULL_K == 1
#define FSR411_UP_ENTRY reimpl_pass1_up
#elif FULL_K == 2
#define FSR411_UP_ENTRY reimpl_pass1_up_2160
#else
#define FSR411_UP_ENTRY reimpl_pass1_up_4320
#endif
// Ultra Performance candidate for FFX_FSR4_PASS_2 (logical neural pass 1 (ConvNextBlock family)).
// Derived from: [private] (entry reimpl_pass1).
// Generation: [private] (mechanical derivation,
// identical compute skeleton, entry renamed to reimpl_pass1_up).
// Official UP evidence (never embedded, hashes only):
//   UP container sha256 940ce08ee8a3e4e895d921c74329918c8292a1d1f5c13e4e69a2dbb59dbdc039 (38588 B, dispatch 15x528x1,
//   root COMPUTE, capture global id 3680, [private])
//   Common reference sha256 38eaa0412dcd046b533c6740dfa8a4265336c2079edfc73f4fbf712d5da7dcd0.
//   Runtime contract: [private]
// Weights: pairs with kT18_UP (sha 3c42fc6e..., [private]).
// EXACT-UP derivation (2026-09-09): normalized DXIL diff of official UP
// 940ce08e vs common 38eaa041 shows t18 bases (bias0 @3456, bias1 @4096,
// bias2 @4736), requant1 (>>7,+63) / requant2 (>>8,+127), guard ml2c_cb[2],
// plane roles/strides all IDENTICAL. Mapped UP immediates:
// (a) W1/W2/W3 = UP container baked tables below (52 DP4A blocks in the same
// CFG first-visit order/labels as common; all 832 u32 differ from common;
// extracted with [private]);
// (b) tail outer scale x32 (UP) vs x64 (common):
// round_ne((s8(center)*2^-6 + acc3*2^-12) * 32).
// Oracle: official UP DXBC + common 5096 u11 prestate + kT18_UP (3c42fc6e)
// + quality 5096 CBV slice + UP dispatch 15x528x1, 0-byte full-arena diff.
#define FSR4_UP_PRESET 1
// ============================================================================
// 4.1.1 pass1 (Global 5096, container 38eaa041...) reimplementation (our_reimplementation)
// ConvNextBlock: 3x3 dw conv 16->16 -> requant -> pw 16->32 + ReLU -> requant
//                -> pw 32->16 -> residual + float requant -> store.
//
// Semantics reconstructed from the 4.0.2 ML2Code ConvNextBlock topology
// (ml2code_runtime/operators/int8_NHWC/Fused/ConvNextBlock.hlsli) and the
// 4.1.1 container DXIL (pass1 (Global 5096, container 38eaa041...)). Weight tables are extracted from the
// container's compile-time constants; biases are read from the captured
// runtime initializer (t18): bias0 i32[16] @3456, bias1 i32[32] @4096,
// bias2 i32[16] @4736. The semantics were validated byte-exact against the
// AMD oracle by [private] before this HLSL was authored.
// Plane roles: reads NHWC plane at scratch base 0, writes the plane
// at 8342464; requant1 (>>7,+63), requant2 (>>8,+127),
// tail scale x64; guard cbuffer reg2.
// ============================================================================
ByteAddressBuffer t18_initializer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

cbuffer MLSR_Optimized_Constants : register(b0)
{
    uint4 ml2c_cb[17]; // reg3.xy = logical tensor width/height
}

static const uint W1[36][16] = {
    { 0x0006fdf7u, 0x0502f9f8u, 0x00fdfe03u, 0xf408fa05u, 0x050c0fdeu, 0xfc01ecfbu, 0xd90c1104u, 0xc23beb11u, 0x020ceffeu, 0x1414ec0au, 0xe91efd11u, 0xda0deb0bu, 0x050906dfu, 0xfffa05fdu, 0x1b0d03fcu, 0xfa17f907u }, // block 0 (dxil label 93)
    { 0x080cf7fdu, 0x020f13f0u, 0x0b08fc02u, 0x0df10404u, 0x020bf6ffu, 0xbf0c15fau, 0x0ff4e509u, 0x49ec0f05u, 0xf4dcf50eu, 0x130601f7u, 0xed3c19f5u, 0x19f10fefu, 0x02030509u, 0xc9fa17f7u, 0xe8dbeff8u, 0x30df08fau }, // block 1 (dxil label 128)
    { 0x00fefe02u, 0x09fcfd02u, 0xfbfcfc01u, 0xfefdfdfeu, 0x0c04fa05u, 0x0afcfc06u, 0x050dff0bu, 0xf6fdfb02u, 0x0311f5f1u, 0xf70afef6u, 0xfaf8fe08u, 0xff01f90eu, 0x0ff90213u, 0x11df001cu, 0x1c19000fu, 0xf5ecf5ffu }, // block 2 (dxil label 160)
    { 0xfc0601eau, 0xef1100f1u, 0x01f005fbu, 0xf913050bu, 0xf315fa15u, 0xf105ee17u, 0x14e0f500u, 0x0d08070cu, 0xef060cf7u, 0xeb1ef2f9u, 0xc9f11dd5u, 0x1c071104u, 0x0307eb05u, 0xfd1404f2u, 0x13ed08dcu, 0x06fb0114u }, // block 3 (dxil label 192)
    { 0xebdf3cfcu, 0x8efae7f5u, 0x2a2a532eu, 0x38bad111u, 0xe34dc606u, 0x5ace1b21u, 0x1cfa2817u, 0x6a060c2au, 0xf8a0fe24u, 0xb3c95131u, 0xec2ffd9cu, 0x3c05ffe1u, 0xe6260011u, 0x050c730fu, 0x290fd4f5u, 0x0d392d3eu }, // block 4 (dxil label 224)
    { 0x00f5fd01u, 0xed0c08feu, 0x04f002ffu, 0xfbff03ffu, 0xf0f8060cu, 0x44fb08efu, 0x010507e2u, 0x07f8f0f6u, 0x0701f904u, 0x19f2f104u, 0xfefe0011u, 0x02e4f50du, 0xe4e71f13u, 0x30ebf6fbu, 0xf5261311u, 0xf00ef9fcu }, // block 5 (dxil label 256)
    { 0xf8fff908u, 0xfff8fd00u, 0x06f9fb03u, 0xfc01ff09u, 0x09f8f41bu, 0xe5f911fau, 0x07f3f4ffu, 0x09e7ff02u, 0xf917ea0du, 0x1feff7feu, 0x07170afbu, 0xd227f42bu, 0x08f3fef6u, 0xf7f405f6u, 0x1210fafdu, 0x13f101f3u }, // block 6 (dxil label 288)
    { 0x0c00f701u, 0xfc0412fbu, 0x110c0900u, 0xf8030503u, 0xf805ff09u, 0x04da0d18u, 0x190b11ecu, 0x05ecdbfbu, 0xeb05f503u, 0x212103ecu, 0xdfe9ed18u, 0x08c4f5f7u, 0x04050706u, 0xfaf8fa12u, 0x0af40ff5u, 0xeb20ff10u }, // block 7 (dxil label 320)
    { 0x00ff04ffu, 0xfd00f902u, 0xf9fbfe07u, 0xfafefe01u, 0x080701f0u, 0xd910f202u, 0xf001050au, 0x06110402u, 0x0aeaffffu, 0xdfff030cu, 0x04e404efu, 0xe811f901u, 0xfd000eecu, 0xd906eeffu, 0xd3f1020bu, 0xff0ffd07u }, // block 8 (dxil label 352)
    { 0xfd01fd11u, 0x0af70809u, 0x0706fff6u, 0x0cef00fdu, 0x07fffff2u, 0xefff15f1u, 0xfcf30002u, 0x1ffe0700u, 0xfd0a0105u, 0x0a00fdffu, 0xff0601f5u, 0xfef2f504u, 0xfef20109u, 0x0000fb04u, 0xe4060800u, 0xfd030600u }, // block 9 (dxil label 459)
    { 0x02f508f6u, 0xffeeec08u, 0x01fb0fe9u, 0xf20bf7feu, 0x05e4ef18u, 0xf8170afeu, 0x13def113u, 0x09d405e7u, 0x0610f6f3u, 0xf1f209feu, 0x1ffbf3eeu, 0x1b0702feu, 0xfaf600ffu, 0xdb0afe0au, 0xfa02040cu, 0x0bfc03f8u }, // block 10 (dxil label 491)
    { 0x0201fbf6u, 0xfc0203f5u, 0xfefefc06u, 0x07010709u, 0x09fc0520u, 0x20e00413u, 0x110202f7u, 0xe205f304u, 0xfb11f9f8u, 0x15020afcu, 0xfc0102f3u, 0xe9f2eaffu, 0x03f6f809u, 0x0d00f9ffu, 0x0204fe09u, 0xf7fd02ffu }, // block 11 (dxil label 523)
    { 0x0cf30af8u, 0xf6ed05feu, 0x0af805f2u, 0xfbfff7f3u, 0xee11ef09u, 0x0bff0906u, 0x152d12fdu, 0xfffdef01u, 0xee041407u, 0x1bee0020u, 0xff16fe1au, 0x0cf704f2u, 0x00f90116u, 0x06fc0911u, 0x0c11000eu, 0x07ebfbf0u }, // block 12 (dxil label 555)
    { 0x05f406f5u, 0xed314a35u, 0x270937feu, 0xe83beb98u, 0x11fde31bu, 0x0a1abdf7u, 0xfcd44814u, 0x10c012d6u, 0xeafa664eu, 0xef10edfeu, 0xd5c6160au, 0x1bd41219u, 0xdae0f021u, 0xcc4b4dd0u, 0x6bde0ef3u, 0xe024f430u }, // block 13 (dxil label 587)
    { 0xff1c00f9u, 0xf4050712u, 0xfbfbf906u, 0x0ef50001u, 0x0dec01f5u, 0xf9de1008u, 0x26171fffu, 0xe72bef0au, 0x0617f4e5u, 0x17fd10e8u, 0x110903deu, 0x0a000300u, 0xf80406fdu, 0x010007f4u, 0x091c15f0u, 0x0113f803u }, // block 14 (dxil label 619)
    { 0xfe0301fcu, 0x04ff0105u, 0xfbec020bu, 0xf8060706u, 0x0400faffu, 0xffeb00f9u, 0x011503e1u, 0x0c08ff0fu, 0x03fe05f7u, 0x0bfe02fdu, 0xf707fd07u, 0xfc01f6f9u, 0x0901fb02u, 0x09fe06f9u, 0xf707fe05u, 0x05f305fdu }, // block 15 (dxil label 651)
    { 0xf91007fdu, 0x0ef50afdu, 0x12190001u, 0x13fefbf7u, 0xf701f905u, 0xfb0af8fau, 0x08f90d0bu, 0xed18fcfau, 0xffff0809u, 0x0af20119u, 0x0dfff3fau, 0x14e5f6f1u, 0xf60b0207u, 0xfbfe0005u, 0x14080a02u, 0xfc02f600u }, // block 16 (dxil label 683)
    { 0x06fdfd0au, 0x18f9fdfdu, 0x010603ffu, 0x02ee07feu, 0x01fb0ceeu, 0xcffd030au, 0xe8ddf9f6u, 0xec22f50au, 0x0301f6f7u, 0xf5fb06ffu, 0x10f9f3f2u, 0x06160302u, 0x00fffcf6u, 0xf708f8f4u, 0xeb050301u, 0x010d0a03u }, // block 17 (dxil label 715)
    { 0xf60706efu, 0x06fee9fcu, 0x0b05040bu, 0xd826fd11u, 0xf301ff09u, 0x03feff03u, 0x16fbfbfbu, 0x11eefb04u, 0x03040505u, 0x0dfbfa06u, 0x01fef9fdu, 0xf40cf4fcu, 0xfe05fc0bu, 0x0805fb04u, 0xfe0500ffu, 0x06f1fe03u }, // block 18 (dxil label 810)
    { 0x100d09f0u, 0xf30b09eau, 0x2de0f20eu, 0x151927fau, 0x11f800f3u, 0x00eb0c04u, 0x0e13fa03u, 0x13f60ff5u, 0x08f8f409u, 0x2b11fff0u, 0x1701f50fu, 0xfce400f5u, 0xfce60901u, 0x04f0f50eu, 0xe51612f3u, 0xf806fdfeu }, // block 19 (dxil label 842)
    { 0x03eafc0eu, 0xfa04f907u, 0xede5fcffu, 0xe3f8faf7u, 0x09fbf100u, 0xf5f10905u, 0x10f4f900u, 0xf4f4f906u, 0x05ff0101u, 0x1406fef9u, 0xf9f7fafeu, 0xee08fdffu, 0x0506f9f5u, 0xef0304fau, 0x0703fd0au, 0x0e040a09u }, // block 20 (dxil label 874)
    { 0x04faf213u, 0x070af907u, 0x0afb070bu, 0xe4090c0eu, 0xfae906f7u, 0x13f5fd09u, 0x0401fe0du, 0xe804ffffu, 0xfa1908eau, 0xe2f7ed08u, 0xf01511f5u, 0xdd2bfb18u, 0xfdff08ecu, 0x03030efeu, 0xf901f408u, 0x11f702f9u }, // block 21 (dxil label 906)
    { 0x2d520438u, 0xe8374d27u, 0xb8fc2ac0u, 0xd03156cbu, 0xe7ffc63cu, 0xaeb0c7e2u, 0x0df4e0c8u, 0x18f3d109u, 0xf9c30717u, 0x3e3504fbu, 0xa305ef0cu, 0x3a41f923u, 0x51445efcu, 0x140ebebdu, 0x08d018fbu, 0x4a08120cu }, // block 22 (dxil label 938)
    { 0x15f504fbu, 0xf8fcf4ecu, 0x30321400u, 0x121e1cfbu, 0x05feff03u, 0x01f8f404u, 0x05ef030bu, 0xfa050908u, 0x0901fcf0u, 0xd6030007u, 0x0a0205f1u, 0x0116fd05u, 0xf50ff707u, 0x1209040fu, 0xe5ecf30fu, 0xffe5fd01u }, // block 23 (dxil label 970)
    { 0x07f301f6u, 0xfa07f7f8u, 0xfd0bf70du, 0x03fe04f7u, 0xfef207f2u, 0xfc00f906u, 0xfe03ff0fu, 0xfcfffff9u, 0xf4000107u, 0x0105fb06u, 0x05e5fbffu, 0x0310080au, 0x00040200u, 0x0cfffc08u, 0xfbfc030eu, 0xf0000002u }, // block 24 (dxil label 1002)
    { 0x08ee0113u, 0xed09f409u, 0xf3ed0ffbu, 0xf3ec1200u, 0xfc15f8f8u, 0x1af7fb00u, 0xfb0af20cu, 0xef140506u, 0x02f2ee21u, 0x1cfe04eeu, 0x0813fd09u, 0x00d005f5u, 0x0208fef1u, 0x0df306fau, 0x1305f8fdu, 0xf9200105u }, // block 25 (dxil label 1034)
    { 0xfa06f4fau, 0xf30cfff9u, 0xf4fcf201u, 0xf617ff07u, 0x07fefcf6u, 0xe9faff01u, 0xf9f1fff9u, 0xf30cfb0au, 0x09f50501u, 0x0103fe02u, 0x01fdf7fbu, 0xfaf9faf5u, 0x07010303u, 0x03fef8feu, 0xfe030c03u, 0x01fa0405u }, // block 26 (dxil label 1066)
    { 0xfefc0500u, 0x19fbffffu, 0xf70b0b04u, 0xe80300f8u, 0x030f00fau, 0x2000e508u, 0xfe1cff08u, 0xd115ec07u, 0x06fdf001u, 0x0a06fe0bu, 0x071e06f3u, 0x15ed0703u, 0xfbf60afcu, 0xf6fffe05u, 0xe702fc01u, 0x0feffaf4u }, // block 27 (dxil label 1161)
    { 0x05f4041au, 0xf1f50710u, 0xfcb4e2f3u, 0x0de101e9u, 0xf5f00e23u, 0x1610f401u, 0xdcf70bfcu, 0xfbff07eeu, 0xf7d0f9e4u, 0xc7fdebe8u, 0xd2f028d3u, 0xf9300602u, 0x0cf50bfdu, 0xfaff1ef9u, 0x1600f220u, 0x151510fcu }, // block 28 (dxil label 1193)
    { 0x0bf9f6f5u, 0x380106f9u, 0x1525fd13u, 0xe6e5e6fdu, 0xfdff05fbu, 0x1312eefbu, 0xe90dfd0du, 0xf00bfdf8u, 0x0a08eaf6u, 0xf00cf7f6u, 0x1206fb10u, 0x09ec0c0du, 0x060c0004u, 0x0df20c0fu, 0x0cfbfcf5u, 0x01e0f6fbu }, // block 29 (dxil label 1225)
    { 0x01120be9u, 0x14f6e40au, 0xf3eafbf0u, 0xdd2bf812u, 0xf7f905feu, 0xe900e605u, 0xf8f113eau, 0xe81c0909u, 0x04e4fb03u, 0x08100ef2u, 0x120004efu, 0x1edafeeeu, 0xf80214f8u, 0x010d0108u, 0xf80e061cu, 0x070d0604u }, // block 30 (dxil label 1257)
    { 0xeaf71440u, 0xd505c717u, 0x21f1efb9u, 0x4d31261cu, 0xb02af4aau, 0xed0fc8d4u, 0x01a15cdbu, 0x3bde0ce8u, 0xb2fc2028u, 0x64e9f917u, 0x22d40007u, 0xf33e3efau, 0x10ecdbfdu, 0xc00a0706u, 0x12fc4ae1u, 0x13f03414u }, // block 31 (dxil label 1289)
    { 0xdc3217deu, 0xfe04fcf6u, 0xd93907e9u, 0x3b0f0af1u, 0xeafd09feu, 0xfe1100fdu, 0xe52407f5u, 0x090a06f1u, 0xdc34f8f1u, 0x45030addu, 0xf63c0405u, 0xea22f015u, 0x070b01f7u, 0xff0008e3u, 0x1c150afdu, 0xfd18fa0cu }, // block 32 (dxil label 1321)
    { 0x01effa0cu, 0xfbfc08fau, 0xf2fb1205u, 0xf1fefffbu, 0xf807fa02u, 0x1303fcf9u, 0x00f9f407u, 0xf20ef708u, 0x10f901edu, 0x1e0003f1u, 0x0020010au, 0xfee6ffeeu, 0xf5ee08feu, 0x01ff09ffu, 0x0b07f30bu, 0x1add01eau }, // block 33 (dxil label 1353)
    { 0xfb19fd15u, 0x6a120202u, 0x1bf2c61fu, 0x05c907f5u, 0x15ffe51cu, 0x14f50d08u, 0x3132f901u, 0x1fcc12f8u, 0xee32fff6u, 0x13fef911u, 0x0bfdfc16u, 0xe82ffb20u, 0x040703fau, 0xe9151307u, 0xf4dd1000u, 0xe408f412u }, // block 34 (dxil label 1385)
    { 0x0cebfd03u, 0xfbfb0af9u, 0x00f706fcu, 0xf1fe0cfau, 0xfbf2060bu, 0x0507f4f8u, 0xfd01fefdu, 0x0bf901f9u, 0x02ef0ae7u, 0xf411edeau, 0xda0718ffu, 0x0b0e16feu, 0x02fa01eau, 0xfcfdff04u, 0xfcfbfafeu, 0xf90e03fau }, // block 35 (dxil label 1417)
};

static const uint W2[8][16] = {
    { 0xb6061af2u, 0x3011e3e2u, 0xfd031a17u, 0x1e06eafeu, 0xcaf52416u, 0xe4d33a2au, 0xf8ef0c0eu, 0xf328d5efu, 0x14061931u, 0x04deb633u, 0x21e10001u, 0x2edd002au, 0x72f468e7u, 0x554d07bau, 0xea0d0c20u, 0x40645f69u }, // block 0 (dxil label 1712)
    { 0x16fcecefu, 0x020eeceau, 0x4327d60bu, 0x060ae3feu, 0x01e9eef6u, 0x38dee9c6u, 0x081a3013u, 0xdcdaf4f1u, 0xfbd2fc63u, 0xea3322c4u, 0x52e102d9u, 0xf7fb39ffu, 0xe4cefc72u, 0xfe0f1eb3u, 0x5fe602e4u, 0xf50c2f0bu }, // block 1 (dxil label 1748)
    { 0x040e13f7u, 0x0d2fd813u, 0x0edaf30au, 0xd412fa07u, 0x9d1a9b14u, 0xb7c0e752u, 0x1f0f0bdeu, 0xbcabcca5u, 0xf1bed9f8u, 0xbc12cd97u, 0xcda2b623u, 0x4a32efd7u, 0x15fdfa16u, 0x16fb02c8u, 0xe51e00ecu, 0xfcdde1dfu }, // block 2 (dxil label 1781)
    { 0xfa3d1217u, 0xf723f812u, 0xfdd6de0au, 0xdbe92806u, 0x270ae7f7u, 0x1420edd1u, 0x5f2cb61bu, 0xfe01d408u, 0x04e414f7u, 0x1005efe0u, 0xc30a1de5u, 0x0b2615ffu, 0x17250fadu, 0x08e8db33u, 0xbd16ec22u, 0x0308e1fcu }, // block 3 (dxil label 1814)
    { 0x0218da0cu, 0xe6ee09e4u, 0xddfb0efeu, 0x35d31b41u, 0x2065ed18u, 0xfb0805edu, 0x2ba33a1eu, 0xf4f009f4u, 0x161be052u, 0x6dfdc1cfu, 0xa5ef55a8u, 0xd7e9e6e6u, 0x1f1ff9f1u, 0x2a1fd8d8u, 0x1420061fu, 0xecfe47e2u }, // block 4 (dxil label 1847)
    { 0xfe0af1a3u, 0x43dbf7f1u, 0x2c002301u, 0x3ad91e02u, 0x1e360027u, 0xc8fbd7e6u, 0x19f7171fu, 0x3c3728d3u, 0xc0061166u, 0xab680318u, 0xb622f521u, 0xdb4cacfcu, 0x021208d8u, 0x20cde1f6u, 0x11ded5f0u, 0x10f71709u }, // block 5 (dxil label 1880)
    { 0xe6fa0958u, 0xce00fdf0u, 0xd909e30du, 0xce39e80eu, 0x000cdb2bu, 0x000b1a19u, 0x0fee11f2u, 0xde0bf536u, 0xbc041371u, 0xbd4d0608u, 0xc127fd2eu, 0xd04daefdu, 0xf4f814ccu, 0xd8e3efbcu, 0xfd0715f1u, 0xf70dfb05u }, // block 6 (dxil label 1913)
    { 0x16fef925u, 0xe5ca15f0u, 0xfefbdb0eu, 0xbe0b0008u, 0x29d2354fu, 0xac0ed004u, 0xfdfd1719u, 0xf5e8e6dbu, 0xf40119a2u, 0xbeeaf2b0u, 0xfc1930e1u, 0xe10bfc14u, 0x1616fae5u, 0xe6f62201u, 0x40150c25u, 0x13e6fe09u }, // block 7 (dxil label 1946)
};

static const uint W3[8][16] = {
    { 0x111110cau, 0xa855e80du, 0x22ea0fd2u, 0x37c41203u, 0x45022948u, 0xf3efdd40u, 0x2ff939d2u, 0xebe95e16u, 0x36160924u, 0x689dfa01u, 0x31192b17u, 0xf7caddeeu, 0x53ece23bu, 0xe70f2414u, 0xe8bc53dcu, 0x0fd5de1cu }, // block 0 (dxil label 2244)
    { 0xbaff1c40u, 0x1bf912eau, 0xde0a1d14u, 0x2be0e03au, 0xf6371bfdu, 0xd39a00cbu, 0xe171e648u, 0x051c07c1u, 0xc4e7112bu, 0xcdcbecddu, 0xf347e91fu, 0x1ebf54e6u, 0x19be110eu, 0xfada3c44u, 0x152119ddu, 0x3c58e7bfu }, // block 1 (dxil label 2279)
    { 0xf7f1e94au, 0x32fdcff5u, 0x29f3fde1u, 0x3908ebe9u, 0x27e6120eu, 0xeb36011au, 0x15eb2be8u, 0x06de19f7u, 0xf61d02feu, 0x9a5019e9u, 0x14d0fedeu, 0xeefe0012u, 0xdd35ed00u, 0x0200dff7u, 0x04d3eaf2u, 0xe9e4ff21u }, // block 2 (dxil label 2361)
    { 0xedfe9a21u, 0xf7e10eefu, 0x0419f731u, 0xc0c1d1beu, 0x24031bdeu, 0x0b4e193du, 0xbdc707cfu, 0xf6c6f80au, 0x2407d136u, 0xddf108deu, 0xd9240e13u, 0x03ba091fu, 0xe4f81212u, 0x070f21d0u, 0xfc07f125u, 0x240f1b15u }, // block 3 (dxil label 2393)
    { 0x72f2f4c2u, 0xf1f9c7f5u, 0x350465dfu, 0xd700c3ebu, 0x04e9f43bu, 0x0ee0fce9u, 0x071c1209u, 0xedfbfac1u, 0xfd090dffu, 0xd7150227u, 0xf80af312u, 0xac060c0au, 0x5bee04cdu, 0x20e20ffau, 0x1bff5cf9u, 0xe1e91af6u }, // block 4 (dxil label 2427)
    { 0xd0120610u, 0xede72ba1u, 0x0822c858u, 0xcb1f2b40u, 0xfafbfce1u, 0xfac41905u, 0xd532ef01u, 0xe0a0f6c0u, 0xf5f318fcu, 0x2a55e832u, 0xfcb60ac7u, 0x1f06ec1du, 0x09eaf2e7u, 0x252e130au, 0xf6b5ebe1u, 0xf7d9f81du }, // block 5 (dxil label 2459)
    { 0x1b063af7u, 0xdf1316e8u, 0x38fe15dfu, 0xf2e734f4u, 0xdfb615f5u, 0x8e5bef2cu, 0xf468e202u, 0xef093ae6u, 0x40f01808u, 0xd82206ebu, 0x19013df5u, 0xe414d6d7u, 0x2c0f04e8u, 0x1ddcf743u, 0x1add31fdu, 0xeaf241e8u }, // block 6 (dxil label 2493)
    { 0xf5170341u, 0x1725080eu, 0x12d0d2e2u, 0x1e0b0605u, 0xf293edddu, 0x04cbd5adu, 0x0d32fe39u, 0x1217ee07u, 0xce15ff1cu, 0x0afcfe0au, 0x1afb09edu, 0x072fe1f5u, 0xe4f2eaebu, 0x070ef8f3u, 0x22f4e8ffu, 0x1e290b17u }, // block 7 (dxil label 2525)
};

// window offsets (dy, dxb) in block order: rows ty..ty+2, cols tx..tx+2
static const uint2 OFF[9] = {
    {0, 0}, {0, 16}, {0, 32},
    {1, 0}, {1, 16}, {1, 32},
    {2, 0}, {2, 16}, {2, 32}
};

int requant_shift(int x, uint shift, int add)
{
    uint bit = (uint(x) >> shift) & 1u;
    return (x + add + int(bit)) >> int(shift); // arithmetic shift
}

uint pack_bytes(int4 q)
{
    // SM 6.6 intrinsic -> DXIL Pack4x8 packMode 2 (SClamp), identical to the
    // 4.1.1 container's requant packs. (A hand-written clamp+byte-compose gets
    // pattern-matched by dxc into a TRUNCATING pack4x8 mode 0, which is what
    // initially caused 87-byte residuals here.)
    return (uint)pack_clamp_s8(q);
}

int int16_wrap(int v)
{
    return ((v & 0xFFFF) ^ 0x8000) - 0x8000;
}

[numthreads(64, 1, 1)]
void FSR411_UP_ENTRY(uint3 tid : SV_DispatchThreadID, uint3 _fsr4_gid : SV_GroupID)
{
    FSR4_VEGA_ZERO_INIT(_fsr4_gid);
    const uint tx = tid.x;
    const uint ty = tid.y;
    const uint tz = tid.z;
    if (tx > (FSR411_WORK_W - 1u) || ty > (FSR411_WORK_H - 1u))
        return;
#if defined(DIAG) || defined(DIAG3) || defined(DIAG4)
    if (ty >= 90u)
        return;
#endif

    // ---- stage 1: 3x3 depthwise conv 16ch -> 16ch, bias0 = t18@7168 ----
    int A8[16];
    [unroll]
    for (int w = 0; w < 4; w++) {
        const uint4 v = t18_initializer.Load4(3456u + (tz << 6) + 16u * w);
        A8[4 * w + 0] = asint(v.x);
        A8[4 * w + 1] = asint(v.y);
        A8[4 * w + 2] = asint(v.z);
        A8[4 * w + 3] = asint(v.w);
    }

    uint4 rowD[9]; // per offset: 4 packed dwords = 16 int8 channels
    [unroll]
    for (int o = 0; o < 9; o++) {
        const uint addr = 0u + FSR411_ROW_FULL * (ty + OFF[o].x) + 16u * tx + OFF[o].y;
        rowD[o] = ScratchBuffer.Load4(addr);
    }

    [unroll]
    for (int g = 0; g < 4; g++) {
        [unroll]
        for (int o2 = 0; o2 < 9; o2++) {
            [unroll]
            for (int k = 0; k < 4; k++) {
                int acc = A8[4 * g + k];
                [unroll]
                for (int i2 = 0; i2 < 4; i2++)
                    acc = FSR4_DOT4_I8_BOTH(rowD[o2][i2], W1[g * 9 + o2][4 * k + i2], acc);
                A8[4 * g + k] = acc;
            }
        }
    }

#ifdef DIAG3
    if ((tx == 252u && ty == 32u) || (tx == 267u && ty == 41u)) {
        const uint dbase = 208u * (ty * 960u + tx);
        [unroll]
        for (int q = 0; q < 9; q++)
            ScratchBuffer.Store4(dbase + 16u * q, rowD[q]);
        ScratchBuffer.Store4(dbase + 144u, uint4(asuint(A8[0]), asuint(A8[1]), asuint(A8[2]), asuint(A8[3])));
        ScratchBuffer.Store4(dbase + 160u, uint4(asuint(A8[4]), asuint(A8[5]), asuint(A8[6]), asuint(A8[7])));
        ScratchBuffer.Store4(dbase + 176u, uint4(asuint(A8[8]), asuint(A8[9]), asuint(A8[10]), asuint(A8[11])));
        ScratchBuffer.Store4(dbase + 192u, uint4(asuint(A8[12]), asuint(A8[13]), asuint(A8[14]), asuint(A8[15])));
        return;
    }
#endif
    // ---- requant 1: round-shift >>8, pack s8 -> conv_result[4] ----
    uint convres[4];
    [unroll]
    for (int f = 0; f < 16; f += 4) {
        int4 q;
        [unroll]
        for (int j = 0; j < 4; j++)
            q[j] = requant_shift(A8[f + j], 7u, 63);
        convres[f / 4] = pack_bytes(q);
    }

#ifdef DIAG4
    if ((tx == 252u && ty == 32u) || (tx == 267u && ty == 41u)) {
        const uint dbase = 208u * (ty * 960u + tx);
        ScratchBuffer.Store4(dbase + 208u, uint4(convres[0], convres[1], convres[2], convres[3]));
    }
#endif
    // ---- stage 2: pointwise 16 -> 32 + ReLU, bias1 = t18@7808 ----
    int A10[32];
    [unroll]
    for (int w2 = 0; w2 < 8; w2++) {
        const uint4 v = t18_initializer.Load4(4096u + 16u * w2);
        A10[4 * w2 + 0] = asint(v.x);
        A10[4 * w2 + 1] = asint(v.y);
        A10[4 * w2 + 2] = asint(v.z);
        A10[4 * w2 + 3] = asint(v.w);
    }

    [unroll]
    for (int b = 0; b < 8; b++) {
        [unroll]
        for (int k2 = 0; k2 < 4; k2++) {
            int acc2 = A10[4 * b + k2];
            [unroll]
            for (int i3 = 0; i3 < 4; i3++)
                acc2 = FSR4_DOT4_I8_BOTH(convres[i3], W2[b][4 * k2 + i3], acc2);
            A10[4 * b + k2] = acc2;
        }
    }

    // ---- requant 2: ReLU + round-shift >>7, pack s8 -> relu_result[8] ----
    uint relu_d[8];
    [unroll]
    for (int f2 = 0; f2 < 32; f2 += 4) {
        int4 q2;
        [unroll]
        for (int j2 = 0; j2 < 4; j2++)
            q2[j2] = requant_shift(max(A10[f2 + j2], 0), 8u, 127);
        relu_d[f2 / 4] = pack_bytes(q2);
    }

    // ---- stage 3: pointwise 32 -> 16, bias2 = t18@8448, raw int32 acc ----
    int A12[16];
    [unroll]
    for (int w3 = 0; w3 < 4; w3++) {
        const uint4 v = t18_initializer.Load4(4736u + 16u * w3);
        A12[4 * w3 + 0] = asint(v.x);
        A12[4 * w3 + 1] = asint(v.y);
        A12[4 * w3 + 2] = asint(v.z);
        A12[4 * w3 + 3] = asint(v.w);
    }

    [unroll]
    for (int p = 0; p < 4; p++) {
        [unroll]
        for (int h = 0; h < 2; h++) {
            [unroll]
            for (int k3 = 0; k3 < 4; k3++) {
                int acc3 = A12[4 * p + k3];
                [unroll]
                for (int i4 = 0; i4 < 4; i4++)
                    acc3 = FSR4_DOT4_I8_BOTH(relu_d[4 * h + i4], W3[2 * p + h][4 * k3 + i4], acc3);
                A12[4 * p + k3] = acc3;
            }
        }
    }

#ifdef DIAG4
    if ((tx == 252u && ty == 32u) || (tx == 267u && ty == 41u)) {
        const uint dbase = 208u * (ty * 960u + tx);
        ScratchBuffer.Store4(dbase + 224u, uint4(relu_d[0], relu_d[1], relu_d[2], relu_d[3]));
        ScratchBuffer.Store4(dbase + 240u, uint4(relu_d[4], relu_d[5], relu_d[6], relu_d[7]));
        ScratchBuffer.Store4(dbase + 256u, uint4(asuint(A12[0]), asuint(A12[1]), asuint(A12[2]), asuint(A12[3])));
        ScratchBuffer.Store4(dbase + 272u, uint4(asuint(A12[4]), asuint(A12[5]), asuint(A12[6]), asuint(A12[7])));
        ScratchBuffer.Store4(dbase + 288u, uint4(asuint(A12[8]), asuint(A12[9]), asuint(A12[10]), asuint(A12[11])));
        ScratchBuffer.Store4(dbase + 304u, uint4(asuint(A12[12]), asuint(A12[13]), asuint(A12[14]), asuint(A12[15])));
        return;
    }
#endif
    // ---- tail: residual + float requant, pack s8, store 4 dwords ----
    const uint centerAddr = 0u + FSR411_ROW_FULL * (ty + 1u) + 16u * tx + 16u;
    const uint4 center = ScratchBuffer.Load4(centerAddr);
#ifdef DIAG2
    if ((tx == 252u && ty == 32u) || (tx == 267u && ty == 41u)) {
        const uint dbase = 192u * (ty * 960u + tx);
        ScratchBuffer.Store4(dbase, uint4(asuint(A8[0]), asuint(A8[1]), asuint(A8[2]), asuint(A8[3])));
        ScratchBuffer.Store4(dbase + 16u, uint4(asuint(A8[4]), asuint(A8[5]), asuint(A8[6]), asuint(A8[7])));
        ScratchBuffer.Store4(dbase + 32u, uint4(asuint(A8[8]), asuint(A8[9]), asuint(A8[10]), asuint(A8[11])));
        ScratchBuffer.Store4(dbase + 48u, uint4(asuint(A8[12]), asuint(A8[13]), asuint(A8[14]), asuint(A8[15])));
        ScratchBuffer.Store4(dbase + 64u, uint4(convres[0], convres[1], convres[2], convres[3]));
        ScratchBuffer.Store4(dbase + 80u, uint4(relu_d[0], relu_d[1], relu_d[2], relu_d[3]));
        ScratchBuffer.Store4(dbase + 96u, uint4(relu_d[4], relu_d[5], relu_d[6], relu_d[7]));
        ScratchBuffer.Store4(dbase + 112u, uint4(asuint(A12[0]), asuint(A12[1]), asuint(A12[2]), asuint(A12[3])));
        ScratchBuffer.Store4(dbase + 128u, uint4(asuint(A12[4]), asuint(A12[5]), asuint(A12[6]), asuint(A12[7])));
        ScratchBuffer.Store4(dbase + 144u, center);
        return;
    }
#endif
#ifdef DIAG
    if (ty < 90u) {
        const uint dbase = 96u * (ty * 960u + tx);
        ScratchBuffer.Store4(dbase, uint4(asuint(A12[0]), asuint(A12[1]), asuint(A12[2]), asuint(A12[3])));
        ScratchBuffer.Store4(dbase + 16u, uint4(asuint(A12[4]), asuint(A12[5]), asuint(A12[6]), asuint(A12[7])));
        ScratchBuffer.Store4(dbase + 32u, uint4(asuint(A12[8]), asuint(A12[9]), asuint(A12[10]), asuint(A12[11])));
        ScratchBuffer.Store4(dbase + 48u, uint4(asuint(A12[12]), asuint(A12[13]), asuint(A12[14]), asuint(A12[15])));
        ScratchBuffer.Store4(dbase + 64u, center);
        uint4 cr = uint4(convres[0], convres[1], convres[2], convres[3]);
        ScratchBuffer.Store4(dbase + 80u, cr);
        return;
    }
#endif
    const bool inRange = tx < ml2c_cb[2].x && ty < ml2c_cb[2].y;
    const uint outRow = FSR411_BASE_IN + FSR411_ROW_FULL * (ty + 1u) + 16u * (tx + 1u);

    [unroll]
    for (int d = 0; d < 4; d++) {
        int4 lanes;
        [unroll]
        for (int j3 = 0; j3 < 4; j3++) {
            const int cbyte = (int)(((center[d] >> (8 * j3)) & 0xFFu) << 24) >> 24;
            const float t1 = float(cbyte) * 0.015625f;               // 1/64
            const float t2 = float(A12[4 * d + j3]) * 0.000244140625f; // 2^-12
            const float r = round((t1 + t2) * 32.0f); // UP x32 (common x64, see header)
            lanes[j3] = int16_wrap(int(r));
        }
        const uint val = inRange ? pack_bytes(lanes) : 0u;
        const uint addr = inRange ? (outRow + 4u * d) : 134217728u;
        ScratchBuffer.Store(addr, val);
    }
}
