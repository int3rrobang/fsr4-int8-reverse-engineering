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
#define FSR411_UP_ENTRY reimpl_pass5_up
#elif FULL_K == 2
#define FSR411_UP_ENTRY reimpl_pass5_up_2160
#else
#define FSR411_UP_ENTRY reimpl_pass5_up_4320
#endif
// Ultra Performance candidate for FFX_FSR4_PASS_10 (logical neural pass 5 (FasterNetBlock numFeatures=32)).
// Derived from: [private] (entry reimpl_pass5).
// Generation: [private] (mechanical derivation,
// identical compute skeleton, entry renamed to reimpl_pass5_up).
// Official UP evidence (never embedded, hashes only):
//   UP container sha256 4fa638956bb6955315d423921b09c789836d0216a10a1457fc57a54538466cf9 (67892 B, dispatch 8x264x1,
//   root COMPUTE, capture global id 3692, [private])
//   Common reference sha256 d071612eb9273498d7f5a0b7f5599fa1ad8e83699a81b7795a14d783722e8350.
//   Runtime contract: [private]
// Weights: pairs with kT18_UP (sha 3c42fc6e..., [private]).
// EXACT-UP (derived from official UP DXBC 4fa63895..., never embedded):
//   weight tables W0[36]/W1[32]/W2[32] = UP container DXIL literal tiles in
//   CFG program order ([private] --entry pass5).
//   Full-DXIL diff vs common d071612e... shows NO other immediate change:
//   bias bases (t18@19968/@22144/@24448), stage requants (>>8,+127 both),
//   tail (resid 2^-6/2^-5 select, acc 2^-13, final x32), geometry, guards,
//   scratch bases and CBV usage are all identical — weights-only delta.
// Oracle per pass: official UP DXBC + captured pre-state + kT18_UP +
// geometry above, byte-exact scratch compare (same as Quality EXACT_411).
#define FSR4_UP_PRESET 1
// ============================================================================
// 4.1.1 logical pass 5 reimplementation (our_reimplementation) - Global 5108
// FasterNetBlock numFeatures=32 (4.0.2 reference
// ml2code_runtime/operators/int8_NHWC/Fused/FasterNetBlock.hlsli, MLSR_PASS_4),
// no_scale integer requant variant. Decoded from container
// d071612eb9273498... (fsr4_model_v07_fp8_no_scale_pass5) and validated
// BYTE-EXACT (0 differing bytes) vs the captured oracle by
// [private] before this HLSL was authored.
//
// stage0: partial 3x3 conv on channels 0-15 (16 ch in/out), taps outside the
//         logical tensor (plane rows 1..270, cols 1..480) skipped
// stage1: pw 32->64 + ReLU (src = conv_result[0..3] + P1 passthrough pixel)
// stage2: pw 64->32
// tail:   out = s8clamp(i16wrap(round_ne((s8(resid)*2^-6|2^-5 + s8(acc)*2^-13)*32)))
// biases: t18@19968 i32[16], @22144 i32[64], @24448 i32[32]
// requant: (>>8,+127) for BOTH stages (pass4 had stage0 (>>7,+63))
// tail:   residual scale 2^-6 plane0 / 2^-5 plane1 (DXIL select); final x32 both
// input:  pass4's dual planes at 12537792 / 14635456
// output: recycled pass3 dual planes at 8342464 / 10440128, pixel (ty+1,tx+1)
// ============================================================================
ByteAddressBuffer t18_initializer : register(t18);
RWByteAddressBuffer ScratchBuffer : register(u11);

cbuffer MLSR_Optimized_Constants : register(b0)
{
    uint4 ml2c_cb[17];
}

static const uint W0[36][16] = {
    { 0xfcfbfd09u, 0x0103fefcu, 0xef011701u, 0xfbfefb06u, 0x0a0308f8u, 0xff04fffdu, 0x04fffdf8u, 0xf6fff003u, 0xfb03e819u, 0x0be90304u, 0xe2d803feu, 0x1b03f7fdu, 0x0116e007u, 0x05e60614u, 0xf0de1606u, 0x1b09f4f6u }, // block 0 (dxil label 96)
    { 0xee20e8fau, 0x01f614f1u, 0xf7dd16ecu, 0xf70e10fbu, 0xfcfdfb0au, 0xf90a0309u, 0x01000303u, 0xff05f102u, 0x0b0efaf1u, 0xeaed0c18u, 0x08f110f7u, 0x05ef0e21u, 0xeeec1bf2u, 0xdb0500fbu, 0x1d2df8ffu, 0xe7000e15u }, // block 1 (dxil label 131)
    { 0xfb13fdf3u, 0x0b050fe4u, 0xf2fae9ffu, 0x040619e2u, 0x0efcf709u, 0x15fa0a01u, 0x00fd0108u, 0xfafbfa04u, 0x05e61dffu, 0x1602e6f1u, 0x132cf007u, 0xe500ebfdu, 0xf7f70cf5u, 0x0707f8f1u, 0xfb0c0a05u, 0xff0502eeu }, // block 2 (dxil label 163)
    { 0x090834dfu, 0xf80404f7u, 0x2b21d3fau, 0xf3eeeff9u, 0x1308121fu, 0xff0d01efu, 0x02e40bebu, 0x090be3fbu, 0x09e822ecu, 0x0a0cfcdfu, 0x082bfdfcu, 0xf8f70f01u, 0x05f6e3eau, 0xf70df3edu, 0xf5f01715u, 0x160b09e9u }, // block 3 (dxil label 195)
    { 0x15e31533u, 0x28dd0001u, 0xcb05e935u, 0x131407e2u, 0xd706e1aau, 0xf3dde515u, 0xce25eb29u, 0x420f0eb5u, 0xdef2cee6u, 0x1c44371du, 0xf5d80d11u, 0xf5eae00du, 0xf2d31c1du, 0x27e22319u, 0xf40ebdf8u, 0xbeeacffeu }, // block 4 (dxil label 227)
    { 0x0502d701u, 0xe9f3e90cu, 0xfd282306u, 0xe3f8091du, 0xfbf2f817u, 0x090c15fau, 0x110b19fbu, 0xfa0e0620u, 0x0317020au, 0xf4f1fdfcu, 0xfdecebf9u, 0xf5e7f305u, 0xec101215u, 0xe6011302u, 0xfad60c0eu, 0x070e03eeu }, // block 5 (dxil label 259)
    { 0xf705feefu, 0xf8fff705u, 0x04f40ef8u, 0x080af5ffu, 0x0cfdf512u, 0x0702ff00u, 0x0200fcfau, 0xff03e504u, 0x08fa1d17u, 0xe103e8f8u, 0x091ae1f5u, 0xdaf2ef14u, 0xf3fc20f2u, 0xf3f80505u, 0x0d0df701u, 0xf9fc09ffu }, // block 6 (dxil label 291)
    { 0x080a0600u, 0xfd0c03fcu, 0x0b05010cu, 0xef0c0bfcu, 0x13f7150eu, 0xef0a00f5u, 0x080902fcu, 0x0904f319u, 0x1b0af40eu, 0x21e301ffu, 0xe9e71002u, 0x2117f905u, 0x1401e30eu, 0xf0fadef0u, 0xeee30a08u, 0xedf2d6fdu }, // block 7 (dxil label 323)
    { 0x040a09f7u, 0xee0903ffu, 0xf8f0f7f5u, 0x0cfbfbf2u, 0x010212ffu, 0x0b04fe00u, 0x0c04ff0cu, 0xeaf2fe04u, 0xedf4faf0u, 0xf9fa03ffu, 0xfff609f4u, 0x1c010406u, 0xf9f7e6e8u, 0x06fe00fau, 0x02fc1106u, 0x1500fe01u }, // block 8 (dxil label 355)
    { 0x040302fbu, 0xf0fefa04u, 0x00f9fbf7u, 0x0eecfe0bu, 0x10001403u, 0xfffcf3f9u, 0x0403060cu, 0xfb01f615u, 0xfcda23f6u, 0x0500f6f9u, 0x022212fau, 0xf0f0f4ffu, 0xf8fb10f5u, 0x060affebu, 0x0c18f9f4u, 0x0e040003u }, // block 9 (dxil label 470)
    { 0xf8fe04fdu, 0xf7fd0503u, 0xfd17fe07u, 0xf5faf9e5u, 0xf601f409u, 0x2bf7ebdcu, 0xfb0d0af3u, 0xebf20f06u, 0x0106e8ecu, 0xeaf4030au, 0x20fd13feu, 0xed0b0933u, 0x0aef051fu, 0x0ffcf7fcu, 0xff17fffbu, 0x0017fe08u }, // block 10 (dxil label 502)
    { 0xfd01fefdu, 0x03000507u, 0x100605feu, 0x01fcf2fcu, 0x000d05f7u, 0x0c050ceeu, 0xf8fbeb05u, 0x02fc17f8u, 0xfd040af7u, 0x0102fe13u, 0x0e06f602u, 0x02ff04f0u, 0x030af4f6u, 0xfd06fc02u, 0x0a0702fcu, 0x0af90f03u }, // block 11 (dxil label 534)
    { 0x1c111af6u, 0xeeffecfau, 0x03f3f3e2u, 0xfee5ea03u, 0xf9fcfd10u, 0x05fbeff8u, 0xf2e30713u, 0x21f0f2fau, 0xfd1804d4u, 0xf6041ffdu, 0x09dbdd2bu, 0x14f60308u, 0x07fb1019u, 0x08fffdfdu, 0xf9ff03f9u, 0x05edeef9u }, // block 12 (dxil label 566)
    { 0x08d11a2eu, 0x2ee2fc00u, 0xebb7dd1au, 0xf8012f08u, 0xd4f9dec8u, 0x031d0a3au, 0x06fc0a16u, 0x310b1df0u, 0xcc132f1eu, 0xe01115e1u, 0x06f3f1bau, 0xf0fefb13u, 0x152dfa0bu, 0xf7111e24u, 0xf8d52e4bu, 0xc95cd925u }, // block 13 (dxil label 598)
    { 0xf9100bf3u, 0xf9f60b08u, 0x010f0dfeu, 0x0f08fe00u, 0xfc06ed17u, 0x0100f301u, 0xfd060ffau, 0xf7e7ff0du, 0x0809ea05u, 0xee03edf1u, 0xef0b1006u, 0xdc05f506u, 0xefec020fu, 0x10fbe9ecu, 0x0114f803u, 0xecf70c02u }, // block 14 (dxil label 630)
    { 0xf404f813u, 0xfe08f805u, 0xfc14fe00u, 0xfa0107f9u, 0xfa08040eu, 0xec03f00eu, 0x08fef5fdu, 0xfbfcf605u, 0x00f6df06u, 0x0c06ed10u, 0x05f30100u, 0xfefb00f0u, 0x0104e916u, 0xfc04ed04u, 0xf7fdfcfeu, 0x09f5ef04u }, // block 15 (dxil label 662)
    { 0x0d18ddf4u, 0x110cf2f8u, 0xf6080603u, 0x0ef800f9u, 0x0105260au, 0x00fdf310u, 0x0b1000f0u, 0x03f3ee0bu, 0x1d1003f4u, 0xf8e708f3u, 0xe70900ffu, 0x010cfaf6u, 0x0df6f7e3u, 0x19f6fefau, 0x0901fb05u, 0x18fc0cf2u }, // block 16 (dxil label 694)
    { 0x080808fcu, 0xfbf60305u, 0xf912f903u, 0x02ff09fdu, 0xfb021bffu, 0xfcf4f1f9u, 0x03f1e90au, 0x00fffc04u, 0xfc011203u, 0x08f905ffu, 0xfe07fd06u, 0xfefe01f6u, 0xf10201ffu, 0xfe01fcf2u, 0xfc04faffu, 0x06f701feu }, // block 17 (dxil label 726)
    { 0x020901f7u, 0xf9fa0b06u, 0xfeeef910u, 0x11060900u, 0xf811ef03u, 0x01f01517u, 0xeee10e0fu, 0x0df4fdf3u, 0xfc00fd00u, 0x0b080000u, 0xfafefbfeu, 0x0810faf2u, 0xfd00f8f7u, 0x02f9ff0cu, 0x20f8f911u, 0xf9fe020du }, // block 18 (dxil label 821)
    { 0x11fc0017u, 0xfe0eefe4u, 0xebfafb0cu, 0xfe0804ecu, 0xdbf7ff02u, 0xe51eec1eu, 0x0e1607e9u, 0xedf80d09u, 0x1a12fef7u, 0xfb000d00u, 0x0204f8f9u, 0x0a1aee00u, 0x09040ffau, 0xf503faffu, 0x2212f2e1u, 0xf105fc0bu }, // block 19 (dxil label 853)
    { 0xfe05f701u, 0x05f909ffu, 0x08fe0311u, 0xf90011ffu, 0x0209fa04u, 0x08080b02u, 0x07fffb09u, 0xff020201u, 0xf9feef05u, 0xfbfcfc0fu, 0x08020505u, 0x070afe0eu, 0x0efefa00u, 0x0aebe7fbu, 0x1806f4fdu, 0xf1fcff07u }, // block 20 (dxil label 885)
    { 0xf8f6020cu, 0xfa0008f5u, 0xe5ea1b07u, 0x09f611eau, 0xee07ecd6u, 0x28010802u, 0x00e2fd1bu, 0x23f50be6u, 0xee1be7fau, 0x0b0306eeu, 0xedfa0af9u, 0x0d0ffb06u, 0xe701ecfcu, 0x0c11f6f1u, 0x130bde05u, 0xfa11f4eau }, // block 21 (dxil label 917)
    { 0x3a0b0128u, 0x0e3ef72cu, 0x094df3afu, 0x1c19ea12u, 0x25ee3014u, 0xd809f9b4u, 0xfa1636f3u, 0x194ef6c7u, 0x24b50910u, 0xdcdec107u, 0x0bf7f829u, 0x04ed3205u, 0x14171102u, 0xd647f603u, 0x80d54d11u, 0x150d1919u }, // block 22 (dxil label 949)
    { 0x0cf5f70au, 0xfff1f8fbu, 0xff080c0eu, 0xfb060c09u, 0x07f2ec22u, 0x10ecf528u, 0x091d0be9u, 0xf004f313u, 0xfa071505u, 0x30f903d3u, 0x0a0cd6fbu, 0xdef6f4eeu, 0x0b0aea11u, 0xfaf9f707u, 0xfa1cef11u, 0x0f0ff308u }, // block 23 (dxil label 981)
    { 0x0d0cf51bu, 0xed08f4fcu, 0xf00317fbu, 0xf90cf500u, 0xfbf60506u, 0x00041009u, 0x070803f1u, 0xfb07fd13u, 0x0b03fc05u, 0x01f4f703u, 0xff0204f7u, 0x0401f3feu, 0xf90515f9u, 0x1af807fdu, 0x1609080du, 0x01021ffdu }, // block 24 (dxil label 1013)
    { 0xf30513ddu, 0x10031209u, 0x060ce626u, 0x170b37f4u, 0x01f6fe0du, 0x1e020307u, 0xf71dea22u, 0x0e0002f3u, 0x050615edu, 0x07e50afeu, 0xfe0ef308u, 0x02feefffu, 0xf80af5fcu, 0x060106fau, 0x0816e5ebu, 0xe9060ffau }, // block 25 (dxil label 1045)
    { 0x0c050e01u, 0xf70b12fau, 0xfafe070au, 0x090f11f9u, 0x0e0efef3u, 0xff1809fau, 0xfbf407fau, 0x15fe15f6u, 0xf407faf0u, 0xf40afcf8u, 0xeff308fcu, 0xfb01060du, 0x04f6f50eu, 0x0bf802fbu, 0x0604fbf0u, 0x0b0df2fbu }, // block 26 (dxil label 1077)
    { 0xf4f30a03u, 0x0304fcf7u, 0x0e0d0808u, 0xf800fe14u, 0xf8fc0107u, 0xfd0409f3u, 0x03030107u, 0xfdf508edu, 0x1311e7feu, 0x14fb021du, 0x0af4fc01u, 0x090e0401u, 0x0cf10cefu, 0x11030dfbu, 0x0418fb0cu, 0xeef7fffdu }, // block 27 (dxil label 1172)
    { 0xf028e004u, 0xfeea091au, 0xf3c21a0cu, 0x1706fefeu, 0x0c12ebfcu, 0xf5f8f62du, 0x12eefa14u, 0x15f2f30bu, 0x0e0e18f9u, 0xfd020be0u, 0xf70908f8u, 0xfa08faeau, 0xfaeb010bu, 0x0df50c04u, 0xed00051au, 0xf6f8ebf2u }, // block 28 (dxil label 1204)
    { 0xf905e710u, 0xfbf8f811u, 0xfdf6fc05u, 0x18f6f8efu, 0x110cf804u, 0xfc03f905u, 0x1609050du, 0x04f9fb04u, 0xfa00fc03u, 0x0409f3fau, 0x0804fdf3u, 0xf401f9f4u, 0xf90af408u, 0xe9f90b11u, 0xf6f802fau, 0x0e0df00fu }, // block 29 (dxil label 1236)
    { 0xff120005u, 0xfafffeffu, 0xf7e80607u, 0x130bfaf3u, 0xfa1100eau, 0x0c01150du, 0x1b21fa10u, 0xfb042808u, 0xf30adff7u, 0x04f90805u, 0x0500090au, 0x050d08f8u, 0xf3fff9e0u, 0x07ed2202u, 0x0a06dc2bu, 0xe6f524ffu }, // block 30 (dxil label 1268)
    { 0x1cce0bb9u, 0x263633fbu, 0xc633fc1bu, 0xd0f7f218u, 0xd3e63719u, 0x1718dedcu, 0xa5fbe7d0u, 0xf8f5cd20u, 0xfde3dbfeu, 0xedeee32bu, 0xeb2828f4u, 0xd8fef54du, 0xced1f4feu, 0x0626e1e1u, 0x3eae1df2u, 0xdf172cedu }, // block 31 (dxil label 1300)
    { 0x0dee02f7u, 0x01f4f205u, 0x0e1313feu, 0xfbfaf80eu, 0xfd0ff5f6u, 0x070bf701u, 0xf3f2fa09u, 0x0ffc1101u, 0x00021907u, 0x0ff617f7u, 0x0ffcf103u, 0x160be5dcu, 0x0a030402u, 0x101c08e8u, 0xf408f209u, 0x0301eee5u }, // block 32 (dxil label 1332)
    { 0xf608db08u, 0xfff8f60fu, 0xfef104f5u, 0x12ff07f4u, 0x0c0807f5u, 0xf10003f8u, 0x02020a0au, 0x03f30003u, 0x090a1905u, 0x00fb0901u, 0x0507fd05u, 0xf705ffecu, 0x0a06ebebu, 0x13f30cf8u, 0xfef9fb10u, 0x09fbf9fau }, // block 33 (dxil label 1364)
    { 0x0df61d11u, 0xf7f9f2ffu, 0x121efbfbu, 0xf201f706u, 0xf8040cfau, 0x00200303u, 0x07fd0104u, 0x06061efcu, 0xf013ecf7u, 0x0aed1a08u, 0x06f402fdu, 0xf4f809f3u, 0xf7ee1c1fu, 0xe21b0df4u, 0xf71502e3u, 0xd5faf0f6u }, // block 34 (dxil label 1396)
    { 0xfb030000u, 0x00e702fbu, 0xfc07f406u, 0x0601ff06u, 0x02fefa01u, 0xf80b1300u, 0x020b11feu, 0xfff808fcu, 0x110eee02u, 0x03fceeffu, 0xfb02f0f8u, 0xf4f3f9fbu, 0x0504fd03u, 0x06fb0305u, 0x040402f5u, 0xf005e207u }, // block 35 (dxil label 1428)
};

static const uint W1[32][16] = {
    { 0xcfd9e84bu, 0xdd48eeedu, 0x99f2b0feu, 0xecfe596cu, 0xcb1fa801u, 0xddd3c2c9u, 0x1804d007u, 0x29013809u, 0xdb05ede5u, 0x1d484113u, 0x2cc6c4e8u, 0xeae0dcb3u, 0x09e1def5u, 0x1630d31cu, 0xfff0fdfeu, 0xc105feb9u }, // block 0 (dxil label 1836)
    { 0x0c3d1141u, 0x282e17c7u, 0xb1f6fb29u, 0x06221ce3u, 0xf41a0fcau, 0x1301efbfu, 0xe7f8ccf8u, 0x14f93df9u, 0x15095921u, 0x22b2fcf1u, 0xcfef02ebu, 0x4b054916u, 0x5f050a60u, 0x0ac5f919u, 0xf20e25edu, 0x36f15b44u }, // block 1 (dxil label 1871)
    { 0x440a2330u, 0x152b9ff1u, 0xef05eb2du, 0x330db0ecu, 0x7f4ac927u, 0xfbd6c411u, 0xf1113c16u, 0xe01620ecu, 0x7f39d126u, 0x4ce9d20au, 0x2edbf017u, 0xcffc0f4au, 0xf4224b03u, 0x47e02ebau, 0x0d020fc7u, 0xf529e1c3u }, // block 2 (dxil label 1905)
    { 0xa1e9fbf6u, 0xb6b210f9u, 0xcdf135d8u, 0xbc4616fcu, 0xde00eabau, 0x2e361f23u, 0x0af9d7e0u, 0xf31ad7e5u, 0xd6dc1848u, 0xe306b1f3u, 0x087dd1ddu, 0xd4a7c5d0u, 0x08e9c6f2u, 0xa8d6fa54u, 0x10581a05u, 0x3536f93fu }, // block 3 (dxil label 1937)
    { 0x2503ea3bu, 0x103aee22u, 0x0efa5b20u, 0xeed25bbau, 0x0e050022u, 0xbe14f2e3u, 0xe2fbd258u, 0x16e804ebu, 0x6dbb2bd3u, 0xd2f837f7u, 0x0d011d44u, 0x291410efu, 0xbd0402f4u, 0xc906240du, 0xe5f516f5u, 0xc21538ddu }, // block 4 (dxil label 1971)
    { 0xf81b18d4u, 0xeb0be9e4u, 0xf516e307u, 0xf8e0331eu, 0x8d07f832u, 0xfa188f77u, 0xb3120271u, 0xe1103bf0u, 0xdeeecf52u, 0xec103ef9u, 0x0d1f0a21u, 0xfa04c731u, 0xeedc2e60u, 0x2dfe1437u, 0x1a1a47f3u, 0xe71619dcu }, // block 5 (dxil label 2003)
    { 0xfaffe9f6u, 0x3c310b05u, 0xed18175cu, 0x2040f7f2u, 0x00effb05u, 0x67f5de37u, 0xf71342c4u, 0x240708e9u, 0x34aecf21u, 0xc301ee27u, 0xa713201fu, 0xf9e718ebu, 0x0e0802fdu, 0xa81736fbu, 0xfc121f37u, 0x4b13d73cu }, // block 6 (dxil label 2037)
    { 0xd220d70au, 0x2506f90au, 0x231567e5u, 0xf9e52264u, 0xe8f5d8e6u, 0xecbbe60au, 0x2c08ef5eu, 0x0117eff0u, 0x18d67626u, 0xfedbd5d7u, 0x3311effau, 0x13c2cb10u, 0x06ddd6c7u, 0xbf0b11f5u, 0xdb340b16u, 0xf203d612u }, // block 7 (dxil label 2069)
    { 0xe71d1630u, 0x09eab414u, 0xb7e31013u, 0x1413e241u, 0x10f61329u, 0xdaff311du, 0x1016df22u, 0x141e6eedu, 0x7014ee06u, 0x24290b36u, 0x03d1fadbu, 0x17a62707u, 0x0b18e5edu, 0x22f0080du, 0x17083744u, 0x2cf8e631u }, // block 8 (dxil label 2103)
    { 0x02162fccu, 0x5756ed17u, 0x1407b3efu, 0xb405dec1u, 0xd82a692cu, 0x04d3c347u, 0x1ae4b9ecu, 0xcb72144bu, 0x07112104u, 0xedfb3131u, 0xd02c27f2u, 0x4b16dd1cu, 0xe11728efu, 0x28d53c07u, 0x2bf8e9d0u, 0xf105eefeu }, // block 9 (dxil label 2135)
    { 0x14010862u, 0x2ec93ca3u, 0xb10103ebu, 0x14341fb7u, 0xf7d32508u, 0xef08f012u, 0xf04e1900u, 0x26c8c9eau, 0x3edbf480u, 0xe6e7e2ebu, 0x34280fc5u, 0xaa1a10d4u, 0x2219616bu, 0xc4f32611u, 0x1c9b30d0u, 0x0bb28f2fu }, // block 10 (dxil label 2169)
    { 0xfdfd0734u, 0x2422f413u, 0x2f2be406u, 0xdf29d3dau, 0xcd4f1989u, 0x562f6f60u, 0xdb934ae5u, 0x3f3be40eu, 0x21e4f10du, 0xcb1a0f19u, 0xb51c0444u, 0x6222fbbfu, 0xe2eaf7f4u, 0xe90c2819u, 0xfeead526u, 0x020db194u }, // block 11 (dxil label 2201)
    { 0x0bf4e70au, 0x1914de25u, 0x02120cf3u, 0x0d10d418u, 0xd1f4f826u, 0x01250ee1u, 0x1eea4404u, 0xead6f3c8u, 0xf5276bfau, 0x40e5fc3du, 0xd339d525u, 0xccd40bf7u, 0x1feef40au, 0xf1ee4ae1u, 0x110becfeu, 0xff15021eu }, // block 12 (dxil label 2235)
    { 0x16a606ebu, 0x04fc2eb8u, 0xcddb1dbcu, 0x24d10f04u, 0x49ebfc24u, 0x092aef12u, 0xdb2311f4u, 0xff521401u, 0xfde7e213u, 0xf7f80fe0u, 0x01dbecd8u, 0x1e1b4ad2u, 0x16f5b1fau, 0x4fe5f118u, 0xede6d605u, 0xcaea1c12u }, // block 13 (dxil label 2267)
    { 0x3c800d01u, 0xfee82605u, 0x100be0b2u, 0xf8805a39u, 0x15e6f317u, 0xf6f839fdu, 0xb01704d3u, 0xc407df14u, 0x1ffc0423u, 0x3ef8ef18u, 0xf21c01edu, 0x3313d501u, 0xd2f3f612u, 0xfd2bd00eu, 0xfd2eedeau, 0xd7fc0f00u }, // block 14 (dxil label 2301)
    { 0xd3f2f8feu, 0x433548deu, 0xd2ebb5feu, 0x3d2202bau, 0xc402101eu, 0xebde2e04u, 0x6befd4e0u, 0x36ed102du, 0xe3e1f5ddu, 0xc2fb4df0u, 0xe5190d21u, 0xf2fa45ffu, 0xe70e1653u, 0x1e1a21edu, 0x19f52216u, 0xe406afb1u }, // block 15 (dxil label 2333)
    { 0xddf7f900u, 0x0fe7f91bu, 0xe7e216f0u, 0x04030af3u, 0x1d3702ecu, 0xd0ef00efu, 0xd058ececu, 0x400e2317u, 0xf5e8f807u, 0xf9f413feu, 0xeaf71bc2u, 0xe32a331du, 0xdd25daefu, 0xfffc03efu, 0xf5cb0220u, 0x08f4e41fu }, // block 16 (dxil label 2367)
    { 0xf0d2f60cu, 0xeb5101fdu, 0xa2f9f7d8u, 0x10efef17u, 0x35da1ee7u, 0xc3f0131cu, 0xf10df20cu, 0xfc298200u, 0xd8b50b00u, 0xf0190810u, 0x51e8c221u, 0x46242d7eu, 0x9631181au, 0xe6ecf84au, 0xa01b2d1bu, 0xca6d5d1bu }, // block 17 (dxil label 2399)
    { 0xf8fbe31cu, 0xd5f81a25u, 0xef1be222u, 0x17ff07c5u, 0xed17bcf6u, 0x0c061c14u, 0x03f2fe2du, 0x1ef5e5fbu, 0xfee51558u, 0xcf14f44eu, 0x136fedaeu, 0xc8391604u, 0xf32364d9u, 0x15f335bdu, 0x2cd604ceu, 0xe7395627u }, // block 18 (dxil label 2433)
    { 0xa717b91au, 0xc125a718u, 0xced8941bu, 0x1edb033cu, 0xc9e8e359u, 0xff1272d1u, 0x7abab915u, 0x4f4d07e6u, 0x8f20df54u, 0x383ce7fdu, 0x14000359u, 0x2adfd317u, 0xe7d563acu, 0x31ffb118u, 0x27fe201cu, 0x462be536u }, // block 19 (dxil label 2465)
    { 0xecaae944u, 0x34a3d505u, 0x4bb9f15du, 0xd830bfdeu, 0xf210c8d5u, 0xd7f425d9u, 0x0609ef02u, 0xe3b3e208u, 0xea08b5f0u, 0xe6da3ee0u, 0x0b1513fcu, 0xf0cbe4e0u, 0xe62dd430u, 0xf90406e3u, 0x24d8eda5u, 0x49f61ce4u }, // block 20 (dxil label 2499)
    { 0xe508aa23u, 0x17da1b0bu, 0x1ae8dfe0u, 0xffe54b13u, 0xd49f4e18u, 0x0df72d0bu, 0xacc44481u, 0xcac80bfeu, 0xfd09f4deu, 0xed18e9c6u, 0xc2fcebe3u, 0xfdafc81fu, 0xd018f3feu, 0x3424f5f3u, 0x0a115c0au, 0x03ff0b3bu }, // block 21 (dxil label 2531)
    { 0xfa160035u, 0xf7fac426u, 0x0660f4cdu, 0xd3e2e919u, 0xf40510fau, 0xdf36f439u, 0x5205e8fbu, 0x0a200216u, 0x21ea04f7u, 0x0882c00eu, 0xe0f4c2ffu, 0xfe35e7e9u, 0xeed3bad5u, 0x0a12e4e2u, 0xf2dee91au, 0xecdaf541u }, // block 22 (dxil label 2565)
    { 0xb93de627u, 0xb8740513u, 0x2a09091bu, 0x0a08f40eu, 0xe322e7feu, 0x4ada4fabu, 0x2d2a11eau, 0x2e401ee2u, 0xcefdfe21u, 0x10ed421bu, 0x1d08fb02u, 0x2e00f3e7u, 0x36ae52f4u, 0x3754d0c0u, 0x0008b818u, 0xc205dbe3u }, // block 23 (dxil label 2597)
    { 0x24f9f6feu, 0xf43cdfb6u, 0xcedcd631u, 0xe90bea08u, 0xd5ee20e8u, 0xf11a12b8u, 0x4440662du, 0xcbec0858u, 0xd612fdf7u, 0x2bd8ee29u, 0x3f3c1daeu, 0x04ed9b0cu, 0x49def403u, 0xe31f030fu, 0x030fdd30u, 0x02eceefbu }, // block 24 (dxil label 2631)
    { 0xacc17203u, 0x1cca4cfcu, 0xdce33a86u, 0xdc2d20deu, 0xa504edf8u, 0x0309e3d2u, 0xf0001201u, 0xd2de011du, 0xb2d021fau, 0x13e1b411u, 0x40f43806u, 0x050f2416u, 0xc039da29u, 0xfc0f48f6u, 0xbb3b37f5u, 0x0ae925a2u }, // block 25 (dxil label 2663)
    { 0x08d2d835u, 0xfbefc6d7u, 0xf8d10f0fu, 0xb91f1424u, 0x020c3e1bu, 0xce1a604cu, 0x1c2aa836u, 0x164068f4u, 0xf5f5e20eu, 0x1a1afbddu, 0xf41009cau, 0xbc0e1704u, 0xe4e407dau, 0x09d50adcu, 0xd7c521c5u, 0xd905e314u }, // block 26 (dxil label 2697)
    { 0xfff7db03u, 0x14f40f30u, 0xa92c11ecu, 0x411406d5u, 0xff2ff0d8u, 0xeedefefcu, 0x4411e4d9u, 0xcf463605u, 0x171b0a33u, 0x5629d9fau, 0x1cd5d244u, 0x08e5d901u, 0x1eb9260fu, 0xe924fdc7u, 0x1af213bdu, 0xe12d0539u }, // block 27 (dxil label 2729)
    { 0xde1809f9u, 0xb91c1b11u, 0xec0dfae6u, 0xe81fff2eu, 0xfb029e37u, 0x2facff4fu, 0xdb2341bdu, 0xf7c7fc21u, 0x1adc2119u, 0xce57c727u, 0x1b21e5e7u, 0xfb41010cu, 0x16e1f40fu, 0x27bb120au, 0x2b251519u, 0x33d2e804u }, // block 28 (dxil label 2763)
    { 0x1f4d8056u, 0xc403402cu, 0x802703ccu, 0xf5fc3ce9u, 0x65ced634u, 0x2416aa36u, 0x34abd7f7u, 0xa2fad4cdu, 0xdbb7faffu, 0x1b284d03u, 0x1a0e0329u, 0xe60f50fau, 0x30095b67u, 0xe8f93428u, 0x1a0921dcu, 0x42dae254u }, // block 29 (dxil label 2795)
    { 0x0902fc12u, 0xec18e1d9u, 0xe9fefd0du, 0xfff8effbu, 0xd21af9e0u, 0xd9bf7ae5u, 0x27fdd727u, 0xf1bf0be1u, 0x36e1e6dcu, 0xd52029eau, 0xe9f60b0au, 0xee2cef1eu, 0x1989e60eu, 0x3b20e332u, 0xc5f9ff1du, 0x15120042u }, // block 30 (dxil label 2829)
    { 0xff8ef2e2u, 0xd40608f2u, 0xfd043af8u, 0x270f38efu, 0x050a434au, 0x393bc839u, 0x0bf9f0adu, 0x3212b21au, 0x390bc5fau, 0x11351218u, 0x10cf90ebu, 0xd8f20be6u, 0x2b0e1c1au, 0xdf172841u, 0xf2220112u, 0x19fff81au }, // block 31 (dxil label 2861)
};

static const uint W2[32][16] = {
    { 0xaf0917cdu, 0xd526b6ecu, 0xb1d72adeu, 0x0108ea0au, 0x1a1600f5u, 0xec0427ecu, 0x2dde28f3u, 0x15c9f7c7u, 0xbc1a1cd1u, 0xdb7fdfebu, 0xd913fde7u, 0x1ef940edu, 0x4328c24bu, 0x0bf474d6u, 0x07183e0au, 0x4f0256ddu }, // block 0 (dxil label 3492)
    { 0x15fc0200u, 0xfc0330e6u, 0x11d8fff1u, 0x31c60517u, 0x0dfce02bu, 0xceea0ae6u, 0x09bffffcu, 0xcfd495c3u, 0xf22b5711u, 0xcdf97744u, 0x01ce04ecu, 0x0204e4e4u, 0xf4c72dfcu, 0xead6e3f7u, 0x08daaf06u, 0x1f32230au }, // block 1 (dxil label 3527)
    { 0xebd9005eu, 0xd012fcdbu, 0x094b57e1u, 0x16e535eau, 0xfcc3e1f7u, 0x182738fbu, 0x0913f112u, 0x1121ff35u, 0xc0fa4eb1u, 0x19343833u, 0xeaad40f5u, 0x03eb0319u, 0xb802fd10u, 0x00fff9efu, 0x05fa3f1eu, 0xd20ff333u }, // block 2 (dxil label 3559)
    { 0x46acf6e3u, 0x07fe2a0au, 0xeece2219u, 0xfad3d72bu, 0x250e3114u, 0x2518fc2eu, 0xee2931e8u, 0xf02dd6deu, 0x0bf41750u, 0x334b06e2u, 0xd7dc1e22u, 0xe08bee32u, 0xf7d02aceu, 0x0fd22207u, 0x00e90eeeu, 0x1ca43bd8u }, // block 3 (dxil label 3591)
    { 0xc51cf5f1u, 0xed2fe5e9u, 0x2ffa26f7u, 0x142224cau, 0x08030c24u, 0xc6c51812u, 0x27dc30dfu, 0xeed4e8e7u, 0x150705f2u, 0xc015f001u, 0xf94f1010u, 0xa72063c4u, 0x15faf5fau, 0x0faf03fbu, 0x10a2f025u, 0x2afce449u }, // block 4 (dxil label 3627)
    { 0xef36ef1du, 0xf0f84812u, 0xfa13f832u, 0xd6333821u, 0xdc70d43au, 0xed0ff35au, 0x23f04bd1u, 0xf1e9190fu, 0xc76547ebu, 0xe6fa249eu, 0x0dcb501du, 0x2044ea4fu, 0x00fa50ecu, 0x141ddd19u, 0x22e420f5u, 0x33141be3u }, // block 5 (dxil label 3659)
    { 0x340010d3u, 0xeef9fa06u, 0x2bdd1ff9u, 0xe026cfa8u, 0x01b543ddu, 0xffdcf6e4u, 0x132e0cf0u, 0xed0ac21eu, 0xe17f2c15u, 0xfbeec394u, 0xd70d49a3u, 0xdee312adu, 0x3f651304u, 0x240afea7u, 0xe0f32b2fu, 0x01c0bf27u }, // block 6 (dxil label 3691)
    { 0xd9db14dcu, 0xfeab3cf4u, 0x9abb0b35u, 0xddfb0091u, 0x260413fbu, 0xdf020fddu, 0xfd26f5feu, 0xe34210c4u, 0x100ddc86u, 0x461a61e5u, 0xb1d4080cu, 0x003afc3eu, 0x24a9085au, 0x463ce4fbu, 0xe3e5f9ffu, 0xea12f6efu }, // block 7 (dxil label 3723)
    { 0xbd13d393u, 0xffb62a15u, 0xcb363425u, 0xdceeede6u, 0x0c14e21au, 0xd21ac700u, 0x09943b0du, 0xcbe0e213u, 0x06f51528u, 0x1b23e8f2u, 0x2fd6f700u, 0x1cea3646u, 0x0c1c0e28u, 0xf73bfaa8u, 0x0109224eu, 0xbe0e1b59u }, // block 8 (dxil label 3759)
    { 0x184bf80bu, 0xcfe4b40cu, 0xfb130131u, 0xe7d0323au, 0xf62ec31fu, 0x28150f12u, 0x2dd011d2u, 0xde2e2eb0u, 0x43a11009u, 0x271817e1u, 0xeadae410u, 0xf63a1922u, 0xf043aee5u, 0x713f0609u, 0x4a1acd01u, 0xcb0e4176u }, // block 9 (dxil label 3791)
    { 0x12d4242cu, 0xea00e10cu, 0x18fa3502u, 0x051914aau, 0xfa003c23u, 0xe5f00ae4u, 0xf71accfcu, 0xd6231207u, 0x18fbbf05u, 0xd3ede629u, 0xfdd8ff25u, 0xe3f3f2b4u, 0xe3806b39u, 0xf635dc0fu, 0xf7b1e713u, 0x08d5df1bu }, // block 10 (dxil label 3823)
    { 0x09a51215u, 0xcf354a0cu, 0xe637fdfcu, 0x0cddc9dau, 0xcf02f6bbu, 0xf4e2e0ffu, 0xeb04da2cu, 0x0c13240du, 0xf9c1f0e8u, 0x0ce7282cu, 0xf1d908f7u, 0x55b11301u, 0xa7eadff2u, 0xbdba19e8u, 0x9ceffa01u, 0x50badf8eu }, // block 11 (dxil label 3855)
    { 0xd1fad4b6u, 0x093dd2f9u, 0xc9dcd6ffu, 0x012217f5u, 0x210e316du, 0x594ddcf8u, 0xf8da4dd4u, 0x02fb0d56u, 0x4217c6f8u, 0x0cee091cu, 0xc5e6d1e9u, 0xd8f0e5cfu, 0x26e2ae23u, 0x1b33a3d2u, 0xffee0fc0u, 0xc7df2a9du }, // block 12 (dxil label 3891)
    { 0xf60f27dfu, 0xf0f26101u, 0x2822120cu, 0x03102a80u, 0xef94eb11u, 0x0a232b2du, 0xf8dfea1eu, 0x120702f4u, 0x36f50757u, 0x01d0cefdu, 0x0294f20du, 0x1ad30cf1u, 0xe6e22742u, 0x32610dedu, 0xf9f8b444u, 0x01f01844u }, // block 13 (dxil label 3923)
    { 0x47d9da33u, 0xc725e7f0u, 0x39262721u, 0xc55304afu, 0x2e02d639u, 0x32a1c1efu, 0xf7fe0d08u, 0xf88216b0u, 0xd4a930d4u, 0xd14deb26u, 0xa40897abu, 0xf8d3eb21u, 0x6c4de2c5u, 0x0df436ebu, 0x00fd30bdu, 0xfbb2f78du }, // block 14 (dxil label 3955)
    { 0xd60956b5u, 0xf8d65f28u, 0xdbe906ceu, 0xb144ed3eu, 0x0a00f305u, 0xf3fd38a9u, 0x2800dcf4u, 0x39d4ccecu, 0xfe5e9941u, 0xe13c00e8u, 0x25f7ff27u, 0x45ac3210u, 0x442fc729u, 0x2fd302c2u, 0x06ff0a11u, 0x1412e6d0u }, // block 15 (dxil label 3987)
    { 0x0205b90du, 0x412b7ecbu, 0xf81e1323u, 0x31bee49du, 0x28ee1008u, 0xcbac4afau, 0x01a6cc5au, 0xfda95418u, 0x2827f7fbu, 0x1e121cfbu, 0x6132f7e6u, 0xf6db4fc0u, 0xa00158f8u, 0xee04a237u, 0xff3acdeau, 0x08b7ff5bu }, // block 16 (dxil label 4023)
    { 0x1355091fu, 0xdf80610fu, 0xd0212afbu, 0xc52fbdd4u, 0xf63367eau, 0x3f3daa17u, 0x33ea05eeu, 0x0bc70b02u, 0xe71a1b0du, 0xcfd5f6f8u, 0x0c9e0634u, 0xe5bab4d5u, 0xe908f70du, 0x1a18063du, 0xe82eda0bu, 0x2016357fu }, // block 17 (dxil label 4055)
    { 0xecdb7e05u, 0x21d4b31fu, 0xf24c1439u, 0x2660d5d4u, 0xca0133e0u, 0xdd05e7e4u, 0xe31d2c41u, 0xf45531f8u, 0x4a4a2302u, 0xe23628fdu, 0xe7ef0ccdu, 0x0cbc2357u, 0xd6cee7c0u, 0x9b8fb13fu, 0x0d1e2efeu, 0x06c22016u }, // block 18 (dxil label 4087)
    { 0x5f37f84bu, 0xecb852f5u, 0xc103dddbu, 0x881df59bu, 0xea33501bu, 0x13064c0fu, 0xd9010f0du, 0xda270f43u, 0x2bcdef0du, 0x44fde0d4u, 0x16d36414u, 0xf2bffab6u, 0x25c6d513u, 0xe82b1e1cu, 0xfb401517u, 0x2cb3104du }, // block 19 (dxil label 4119)
    { 0xf4d33438u, 0x3109bfbfu, 0x06fd31e6u, 0xf423f332u, 0x4b3d3509u, 0x0830e39fu, 0xf03789edu, 0xf632cbefu, 0x0917e0d6u, 0xfd13f2dbu, 0x0aea0822u, 0x0417df0fu, 0xd512350du, 0x3be7fdc1u, 0x16421cddu, 0x24410411u }, // block 20 (dxil label 4155)
    { 0xe5b67235u, 0x3620f6ffu, 0xf0f3e80au, 0xd20fe103u, 0x070cf84cu, 0xd1240622u, 0x30ccefe8u, 0xbbedcae5u, 0xc70d26f8u, 0x41d9f830u, 0xf8f40701u, 0xd83d21d1u, 0xc6fc05e9u, 0xd91bc416u, 0xb14e0fbeu, 0xdb4d08f7u }, // block 21 (dxil label 4187)
    { 0xd525d22fu, 0x141425abu, 0xd33f4ce0u, 0x12e6ac12u, 0x17d908e9u, 0x31f7bcdfu, 0x0c0b7fe0u, 0xeeb52605u, 0xe839644cu, 0xe9e8f82du, 0xb9db3bffu, 0x0511f4ffu, 0xd3c5c1cfu, 0x30f421efu, 0x3c0d06eau, 0x24edda06u }, // block 22 (dxil label 4219)
    { 0x1314ce1eu, 0xfbf04bf2u, 0xf4fcc5dau, 0x0df6cdbeu, 0x4e9a3206u, 0xf65130e5u, 0xd32b1cf9u, 0x3405d45fu, 0xc5e4c145u, 0xdb2fecf7u, 0xd7f6e7dbu, 0x329dfaffu, 0x021f3c1du, 0xf8e933efu, 0x43c51b1bu, 0x032c430eu }, // block 23 (dxil label 4251)
    { 0x110c36fau, 0xf11bed33u, 0xfc063ff8u, 0xf4e80ee7u, 0xf3cf4828u, 0xc5f4c7c2u, 0x2bd2ad19u, 0xb4fa2d68u, 0xb1a6daebu, 0x0be936dbu, 0x28c70435u, 0xc5df30d9u, 0x235510e2u, 0x3f131900u, 0x3a961037u, 0x3e77b0ecu }, // block 24 (dxil label 4287)
    { 0xf03cde01u, 0x045e1402u, 0x0efc16f0u, 0x25f3e03du, 0x00f7ee12u, 0x552ceae1u, 0x3edc0b3eu, 0x03ffb1f8u, 0xf60e34acu, 0xeebe24d4u, 0xe4fc3f00u, 0x30e5d402u, 0xf21ff3fdu, 0x14ec3ae6u, 0x39ed0ef9u, 0x2f2b06bcu }, // block 25 (dxil label 4319)
    { 0x5ac8e144u, 0xd58fa09eu, 0x193b8edfu, 0x02c64246u, 0xf589f7cbu, 0xe3401d1au, 0xe0dc7405u, 0x0cf535c7u, 0x0e6214eau, 0xee5e6afdu, 0xd7bbdb1fu, 0xb634059du, 0x3c352ce1u, 0x1de8c8cfu, 0xdbf3e626u, 0x1e53ea67u }, // block 26 (dxil label 4351)
    { 0xec321d97u, 0xc3cd1eebu, 0x022f2a80u, 0x3a0810b0u, 0xd740d334u, 0xe6eb3c24u, 0xd8d1ffe8u, 0x0204071fu, 0x1d9ee027u, 0x3c0598deu, 0xd121cbf6u, 0xb64afef0u, 0xaade1fd1u, 0xe719dc1cu, 0xf2f7df66u, 0xc2f3e61du }, // block 27 (dxil label 4383)
    { 0x14045420u, 0xb7e8edcbu, 0xc94b4132u, 0x052bc855u, 0x04e4dec5u, 0xa74be516u, 0xde270932u, 0x44fb0b19u, 0xe7b6141au, 0xee50aa28u, 0x04e3e115u, 0xcb29c060u, 0x02fc14e5u, 0xda211718u, 0xd336e7e9u, 0x12ee67dbu }, // block 28 (dxil label 4419)
    { 0x03f2fb14u, 0x161fc7dcu, 0x0102ffd6u, 0xc5e0332fu, 0x31dec304u, 0xc58c2951u, 0x1ce3e1edu, 0x53ea3ceeu, 0xdeb9cfe3u, 0x6541290du, 0x0718c8a7u, 0x33ce0d31u, 0x12172a2du, 0xf1231adeu, 0xfef9e533u, 0xc0ecc305u }, // block 29 (dxil label 4451)
    { 0x02611d11u, 0x10126942u, 0x15310602u, 0x2bfa4daeu, 0xaf1e26fcu, 0xf1d9d13bu, 0x1d3cfe40u, 0xf5eded5bu, 0xf2ee2731u, 0x00ffe406u, 0x0224d808u, 0x28b6ee1eu, 0xf701e706u, 0x25aa85c0u, 0x11f5ddf2u, 0x55092d32u }, // block 30 (dxil label 4483)
    { 0xc9fd15e6u, 0xd6e02c19u, 0xedd11304u, 0x3e14e6c8u, 0xf24c0603u, 0xc9ed1c18u, 0xcb3b18deu, 0xb8ab7a0eu, 0xffc0c3c5u, 0xc80f06feu, 0x3f48d8c3u, 0x20030ad2u, 0xe22e16fdu, 0x0adcf239u, 0xbbaa0610u, 0x2de61561u }, // block 31 (dxil label 4515)
};

int requant_shift(int x, uint shift, int add)
{
    uint bit = (uint(x) >> shift) & 1u;
    return (x + add + int(bit)) >> int(shift);
}

uint pack_bytes(int4 q)
{
    // SM 6.6 intrinsic -> DXIL Pack4x8 packMode 2 (SClamp). (Do NOT name this
    // helper pack_s8: it shadows the intrinsic and dxc emits truncating packs.)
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
    if (tx > (FSR411_HALF_W - 1u) || ty > (FSR411_HALF_H - 1u))
        return;
    const bool inRange = tx < FSR411_HALF_W && ty < FSR411_HALF_H;

    // ---- biases ----
    int acc0[16]; int acc1[64]; int acc2[32];
    [unroll]
    for (int b0 = 0; b0 < 4; b0++) {
        const uint4 v = t18_initializer.Load4(19968u + 16u * b0);
        [unroll] for (int q0 = 0; q0 < 4; q0++) acc0[4 * b0 + q0] = asint(v[q0]);
    }
    [unroll]
    for (int b1 = 0; b1 < 16; b1++) {
        const uint4 v = t18_initializer.Load4(22144u + 16u * b1);
        [unroll] for (int q1 = 0; q1 < 4; q1++) acc1[4 * b1 + q1] = asint(v[q1]);
    }
    [unroll]
    for (int b2 = 0; b2 < 8; b2++) {
        const uint4 v = t18_initializer.Load4(24448u + 16u * b2);
        [unroll] for (int q2 = 0; q2 < 4; q2++) acc2[4 * b2 + q2] = asint(v[q2]);
    }

    // ---- stage 0: partial 3x3 conv, channels 0-15 ----
    [unroll]
    for (int t = 0; t < 9; t++) {
        const int dy = t / 3;
        const int dx = t % 3;
        const int row = int(ty) + dy;
        const int col = int(tx) + dx;
        // logical tensor = plane rows 1..270, cols 1..480
#if FULL_K == 1
        if (row < 1 || row > FSR411_HALF_H_I || col < 1 || col > FSR411_HALF_W_I)
            continue;
#endif
        const uint4 pix = ScratchBuffer.Load4(FSR411_BASE_H2 + FSR411_ROW_HALF * uint(row) + 16u * uint(col));
        [unroll]
        for (int g = 0; g < 4; g++) {
            [unroll]
            for (int i = 0; i < 4; i++) {
                int acc = acc0[4 * g + i];
                [unroll]
                for (int c = 0; c < 4; c++)
                    acc = FSR4_DOT4_I8_BOTH(pix[c], W0[g * 9 + t][4 * i + c], acc);
                acc0[4 * g + i] = acc;
            }
        }
    }
    uint conv_result[8];
    [unroll]
    for (int d0 = 0; d0 < 4; d0++) {
        int4 q;
        [unroll]
        for (int j0 = 0; j0 < 4; j0++)
            q[j0] = requant_shift(acc0[4 * d0 + j0], 8u, 127);
        conv_result[d0] = pack_bytes(q);
    }
    // channels 16-31 passthrough: P1 pixel at the output position
    conv_result[4] = ScratchBuffer.Load(FSR411_BASE_H3 + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u));
    conv_result[5] = ScratchBuffer.Load(FSR411_BASE_H3 + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u) + 4u);
    conv_result[6] = ScratchBuffer.Load(FSR411_BASE_H3 + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u) + 8u);
    conv_result[7] = ScratchBuffer.Load(FSR411_BASE_H3 + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u) + 12u);

    // ---- stage 1: pw 32->64 + ReLU ----
    [unroll]
    for (int o = 0; o < 16; o++) {
        [unroll]
        for (int s = 0; s < 2; s++) {
            [unroll]
            for (int i2 = 0; i2 < 4; i2++) {
                int acc = acc1[4 * o + i2];
                [unroll]
                for (int d1 = 0; d1 < 4; d1++)
                    acc = FSR4_DOT4_I8_BOTH(conv_result[4 * s + d1], W1[2 * o + s][4 * i2 + d1], acc);
                acc1[4 * o + i2] = acc;
            }
        }
    }
    uint relu_res[16];
    [unroll]
    for (int d2 = 0; d2 < 16; d2++) {
        int4 q2;
        [unroll]
        for (int j2 = 0; j2 < 4; j2++)
            q2[j2] = requant_shift(max(acc1[4 * d2 + j2], 0), 8u, 127);
        relu_res[d2] = pack_bytes(q2);
    }

    // ---- stage 2: pw 64->32 ----
    [unroll]
    for (int o2 = 0; o2 < 8; o2++) {
        [unroll]
        for (int jj = 0; jj < 4; jj++) {
            [unroll]
            for (int i3 = 0; i3 < 4; i3++) {
                int acc = acc2[4 * o2 + i3];
                [unroll]
                for (int d3 = 0; d3 < 4; d3++)
                    acc = FSR4_DOT4_I8_BOTH(relu_res[4 * jj + d3], W2[4 * o2 + jj][4 * i3 + d3], acc);
                acc2[4 * o2 + i3] = acc;
            }
        }
    }

    // ---- tail: residual + float requant, two planes ----
    [unroll]
    for (int qq = 0; qq < 2; qq++) {
        const float rscale = (qq == 0) ? 0.015625f : 0.03125f;   // 2^-6 / 2^-5
        const uint rbase = (qq == 0) ? FSR411_BASE_H2 : FSR411_BASE_H3;
        const uint wbase = (qq == 0) ? FSR411_BASE_IN : FSR411_BASE_H1;
        [unroll]
        for (int d4 = 0; d4 < 4; d4++) {
            int4 lanes;
            [unroll]
            for (int j3 = 0; j3 < 4; j3++) {
                const uint raddr = rbase + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u) + 4u * d4;
                const uint rdw = ScratchBuffer.Load(raddr);
                const int rb = (int)(((rdw >> (8 * j3)) & 0xFFu) << 24) >> 24;
                const float v = float(rb) * rscale + float(acc2[16 * qq + 4 * d4 + j3]) * 0.0001220703125f;
                const float rr = round(v * 32.0f);
                int iv = int16_wrap(int(rr));
                lanes[j3] = iv;
            }
            const uint val = inRange ? pack_bytes(lanes) : 0u;
            const uint addr = wbase + FSR411_ROW_HALF * (ty + 1u) + 16u * (tx + 1u) + 4u * d4;
            ScratchBuffer.Store(addr, val);
        }
    }
}
