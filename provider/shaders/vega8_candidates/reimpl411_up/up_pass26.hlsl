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
#define FSR411_UP_ENTRY fsr4_model_v07_fp8_no_scale_postpass_up
#elif FULL_K == 2
#define FSR411_UP_ENTRY fsr4_model_v07_fp8_no_scale_postpass_up_2160
#else
#define FSR411_UP_ENTRY fsr4_model_v07_fp8_no_scale_postpass_up_4320
#endif
// Ultra Performance candidate for FFX_FSR4_PASS_26 (POST).
// Derived from: [private] (entry fsr4_model_v07_fp8_no_scale_postpass).
// Generation: [private] (mechanical derivation,
// identical compute skeleton, entry renamed to fsr4_model_v07_fp8_no_scale_postpass_up).
// Official UP evidence (never embedded, hashes only):
//   UP container sha256 dd91d5c267cce99b0fd00708b69a7347fc666788c894bb42ca1dbec62adf5def (45800 B, dispatch 60x33x1,
//   root POST, capture global id 3716, [private])
//   Common reference sha256 f079cf4e11b8c4bd9921a988a733a098abbb357c6b46ddc58f4964e3f63959f9.
//   Runtime contract: [private]
// Weights: pairs with kT18_UP (sha 3c42fc6e..., [private]).
// DERIVED (exact): normalized-DXIL diff of official UP dd91d5c2... vs official
// common 22379f77... ([private]) shows the
// same 960-dot4 topology/order with all weight/bias immediates differing and
// no other immediate delta besides the requant swap: DW tail (>>8,+127) ->
// (>>7,+63) plain, PW1 ReLU tail (>>7,+63) -> (>>8,+127) (IMax/ReLU placement,
// MuLaw/Gaussian/exposure/epilogue consts, bindings all identical). Tables
// below re-extracted in DXIL order (extractor reproduces the common .hlsli
// byte-exact) and inlined so this lane owns only up_pass22/24/26.hlsl/.dxbc.
// Oracle: official UP DXBC + same prestate + kT18_UP + geometry above,
// byte-exact compare of every written texture/output (same harness as the
// Quality 411_5132_post_replay gate).
#define FSR4_UP_PRESET 1
// post_rev_411.hlsl — clean-room 411 POST (Global 5132 / PASS_26).
//
// Reverses UP container dd91d5c267cce99b0 (entry fsr4_model_v07_fp8_no_scale_postpass_up,
// numthreads 256x1x1, dispatch 60x33, root POST (3245): CBV b1 + SRV t3/t9/t17 +
// UAV u1/u2/u6 + raw u11, no sampler). Nearest official common family is
// 22379f770962cad2 (quality-capture f5c9eaf26bba29d7 is 60x34 with extra
// float/binding deltas; UP matches the 22379f77 family on everything but
// weights/biases/requants).
//
// Findings baked in (DXIL-measured):
// - Neural body structurally identical to 402 post (960/960 dot4 sites share
//   identical SSA/IMM operand patterns in identical order); only embedded
//   immediates differ: 960 weight dwords + 96 int accumulator seeds (biases
//   folded to int, scales folded: dw /128 (UP; common /256), pw1 relu + /256
//   (UP; common /128), pw2 raw int,
//   residual float with 0.0625 / 1/1024 / x16).
// - 16x16 input tiles, linear 256-lane groups, clip to w2 x h2 from CBV
//   (UP: 960x528 with the UP post CBV; common quality: 960x540); arena u11 is
//   962x542x16 int8 with 1-px padding (row stride 15392 B, element 16 B).
// - CT2D 2x2 per thread: recurrent ch (sigmoid, half, u6) + model ch (u1/u2
//   via 3x3 Gaussian + MuLaw + blend + optional RemoveMuLaw).
// - Exposure = t17[0].r / preExposure; colorspace convert iff rcas_enabled==0.

// UP baked int8 tables re-extracted from official UP container
// dd91d5c267cce99b0fd00708b69a7347fc666788c894bb42ca1dbec62adf5def
// (normalized-DXIL diff vs official common 22379f770962cad2...: same 960-dot4
// topology/order, all values differ; extractor [private]
// reproduces post_rev_411_tables.hlsli from the common dump byte-exact).
// Inlined here so this lane owns only up_pass22/24/26.hlsl/.dxbc.
static const int DW_W[576] = {
    67434749, 100336380, 151064058, -166986239, 15794938, 267583490, 50005001, -1244673,
    101053949, 134085120, 218888192, 130810, 184285684, 115866866, 101055994, -117636603,
    -33618684, 48956927, -116130817, -420871944, 15728381, -48761342, -35584519, 170197013,
    -51117326, 217120003, 250612484, 32966662, -218825213, 66062345, 351864840, 65931761,
    -83361019, -201649657, -66585601, -134283278, -16513797, 233509887, -100335096, -253493001,
    -216658925, -150270725, -369094932, -533856751, 16383994, 50069506, 167052800, -33882624,
    134347004, 301789952, 100534535, 16973061, 151320066, 184285190, -49222391, -34473225,
    -16841209, -202437890, -250938628, -33882105, 33555458, 15664634, 100533247, -50592514,
    85068308, -133302523, -65349380, -151981057, -151514605, 34269450, 68416255, 769656324,
    17235208, -603382280, 403173874, 134351361, -48765721, -468516848, 301009415, 417788131,
    267781124, -166462218, -15929862, 520159246, -234490137, -253498098, 335680772, 449512454,
    523037988, -132506147, -769660179, -633476864, 368053269, -33820427, -50607622, 838861324,
    31594512, 268691468, 335863307, 351798033, 202835209, -250938630, 671019753, 537326835,
    404741897, -317723891, -251857908, -498278628, -218360574, -16517880, 84015609, 1154944018,
    -386196706, -132441843, -503184124, 83889421, -50526186, -302439691, 303828977, 199822853,
    100135677, 201977338, -151059706, -248840690, 185203433, 301659378, 585634299, -149161994,
    117504261, -67561993, 33165049, -299960326, 16907781, 65735675, -15662593, -301465085,
    -33356043, 184418300, 82709507, -50067964, 66125054, 32113399, 50464510, 150472963,
    -184089607, -17363713, 117509886, -302119164, 83621377, 167837688, -17431296, -165282049,
    -181272311, -886893543, 102370816, -639244569, -218167305, 16976902, 217587970, 250349817,
    -17238283, 367135220, 66653444, -149353461, 50853896, -284813823, 67766277, -84150274,
    -184354552, -318958345, -34137602, -333576699, -67501315, -17234432, 167578874, -133692669,
    -17102080, 133231624, -167511300, -234880500, 102168305, -15604990, 66648574, 84014582,
    -167182600, -84541435, -66191611, 31852027, 84345087, -17429259, 66454782, -317718530,
    -234290418, -319744767, -452100, -467141879, -1638137, -201062158, 33490422, -182978815,
    -283832297, -789113084, -922098671, -401541359, -484896484, 33760289, -234022635, -320398096,
    -150141696, -86305283, -534575606, -789445388, 81070596, -49941507, 34139900, 385940743,
    -137161753, -200279309, -19459866, -251201783, -18415656, -171307279, -454618141, -520031466,
    -135204895, -103675900, 855450604, -16514038, -83622139, -51250935, -82445815, -436342286,
    69138446, 232986893, 672208655, 132979931, -117506039, -218164749, -436008700, -416746237,
    -182516187, -870114557, -402851830, -66327038, -67106551, -604116727, -652878329, -991712,
    -50070537, 285273872, 503905278, 484185594, -251657483, 283638798, 821437434, 117119985,
    491255738, 938451713, 379912559, -889589269, 535302144, 1930621226, 737411548, 2089712919,
    1314928120, 904341791, 1221387186, -204801028, -627680735, 418435534, -84292120, 624228139,
    -335885531, 708311285, 768870160, -826478032, -353671879, -1220269631, -618929134, 567148797,
    -1052445440, -1127353851, 1025970532, 1508897705, 265545147, -557666579, -836964632, -115340759,
    -1006671104, -519041583, -910162483, 1138294982, -53721043, -552983122, -455883683, 172087024,
    435820487, -351281138, 201589295, -488119102, 170050521, -216145144, 81864701, -763572540,
    79393527, -785388603, 2114318071, 1589303550, 486885872, 880802814, 266945071, -286186021,
    655613754, 1848636159, 503115840, 757206238, 1153244737, -1610477820, -1056993231, -233688536,
    216915469, 82187760, 51117576, -399310879, -151582714, -150471672, 135592946, 618006532,
    -35528180, 150217710, 234424604, -535359508, -83948032, 134935316, -486869236, -183567367,
    336120, 403560206, -101255670, 417857306, 234226710, 134810375, 285733889, -484574214,
    238037495, 2063198757, -404152548, -1757358856, 201185552, 201457932, -235929571, -800723717,
    -134088706, -688461804, 319547382, 871431967, -587914475, -403365633, 303830246, 531372537,
    184164876, 167898624, 182905334, 992282130, 100141569, 386983949, -33360878, 536345858,
    67363832, -234354191, 66457867, 352321000, -67704058, 34268179, 453187358, -116851959,
    -82056969, -401992198, 32970993, -786892038, -181852681, -268896498, -118618646, -536283373,
    150731274, -66843912, 50332411, 18218241, 84737275, 101055754, -16452856, 317915130,
    -34538493, 83430143, 167251970, -116259062, 134348031, 201194758, -99419145, -185075188,
    18482172, 317585158, -49154556, -203095044, -84541451, 217640452, 200149761, 151194890,
    181862132, 132835833, -234555899, 49607945, 99088897, 436333569, -251990519, 352517393,
    50789123, 34667518, 133822976, 235078657, 35259383, 201130757, 50530054, 15401455,
    -116981764, 401730307, -135334400, 135007247, 85918206, 184090883, 33682179, -16908296,
    184942088, -419557122, -183763969, -234489091, 49675526, -285016586, 302057469, 17500403,
    -33815808, 200343295, -150143744, -118880762, 34996994, -233501959, 485758961, -133694223,
    -50661124, 217115398, 370801655, 265426426, -152438521, -34276862, -284289798, -268501229,
    -32508930, 185792779, 838072059, 1123292408, -214564876, 83958299, -133816076, -186644744,
    100660984, -102099720, 85921791, -269483779, 202501123, -472250362, -383456010, -355272173,
    15663621, -433713422, -153415454, -12907259, 201777938, -117369599, 468781812, 538124017,
    -85720827, -152564732, 186645525, -18743039, 30667522, -385615622, -84474144, 37810465,
    281008374, -1379004447, -771818540, -382992066, -133106432, 300158985, 236657156, -35648267,
    -351070719, 218759702, 33820184, 247531997, 83229717, 437906689, 1258156815, 1374426610,
    68353535, -82967554, 101052933, -50264835, -13821188, 436733708, 402590223, -402004745,
    116852221, 32377839, -168032005, -251200506, 116718084, -235076357, -217713155, -84016641,
    -33355539, 218365443, 83102208, 66977539, 15855115, -369164042, 286259457, 402262528,
    -116782593, 133955849, -150536189, -270139400, -150011128, 183110152, -99091451, -269482505,
    -328961, -334564363, 369622271, 402130942, -115796735, 353045761, 184359173, -202246419,
    -15858174, -33419257, -168032773, -300484868, -985850, -401144828, -16971003, 284099583,
    -118554868, 49217031, -33294837, -136705028, 461312, -655109, -150668799, -202244614,
    200408311, 49605617, -101058307, -116784882, 18616813, 352838151, -117504777, -67310074,
    -49873145, 32443649, 101779195, -218103303, -65604082, -335147261, 218043389, 136052481,
};
static const int DW_S[16] = {
    243, 289, 495, 302, -239, -424, -445, -73,
    -105, 96, -295, -68, -493, -109, 111, -186,
};
static const int PW1_W[128] = {
    970005715, -367863232, -909103864, -419804654, 332670735, -1341512424, -220465906, -736754896,
    684163546, 622799335, 85147124, -254279108, 587010006, -285619224, -720173544, -1265174004,
    234485535, 234545351, -153161194, 482279376, 180818322, 219145495, -539829076, 739541706,
    -386128601, 670568189, -873713660, -569523214, 365894874, 133426620, 285797394, -1040572451,
    -353811028, -803997427, 1258161145, -817092832, 383060679, -267543241, -1257120107, 1112773830,
    654164419, 431691318, 805706768, -287125713, -788313536, -531502900, -788732946, 354496726,
    -420333040, 118287078, 456256992, 322579948, 235317317, -93384935, -549050681, 508430117,
    -688251954, 154799847, -1174011104, -1296636697, -80223238, -837287156, -186322380, -149700673,
    -724442137, -17216225, -336386809, 1900606469, -18477913, 956186349, 498005506, -239285759,
    -791862514, -1040953127, 488820228, -403251405, -660476522, -605730575, -1107075530, 1392310267,
    705366074, 152162062, -971640640, 524347953, 1763585500, -605734930, 434902759, 131076044,
    338817315, -268113135, 135339531, 23777035, 556661594, 756793331, 1791996118, -517666310,
    975327706, 352200175, -2081754060, 232981104, -802620993, 336917951, 707726088, 317972232,
    -583350763, -439605009, -405454615, -381304046, 639636533, 588553189, 619431412, -1664154111,
    1462515207, 231607562, -974457846, 1428360575, 1797789451, -372420843, 1239879106, 1075057097,
    333614592, 242951426, -97106211, 221182791, -202973392, -201992438, 1240467419, 287180526,
};
static const int PW1_S[32] = {
    122, -209, 70, -265, 713, 190, 335, 1442,
    -1, -222, 166, 90, 363, -51, -359, 306,
    322, 26, 164, 664, 263, 195, 103, 33,
    295, 71, 401, 197, -94, -1, -151, 48,
};
static const int PW2_W[128] = {
    -1155137003, 634202654, 301913616, 81185221, 668009686, -1159990719, 1392767447, 705247007,
    -60436706, -283844359, 634989839, 36278550, -1326906260, -1775198970, 1692466187, 705588177,
    -454105838, 336719122, -283437031, -552145155, -672925083, -283370749, -105182937, 135913170,
    -9249275, -1110107140, -199367183, 337838101, -904724928, -1004477912, 1038408050, 1235559808,
    -857226727, -103041763, -168870363, -1086998777, 687354588, -279250948, 288472673, 340859031,
    -779366125, 35759878, -855032797, -365759979, 1324892063, 606478081, -487984684, -362098920,
    -444664802, -453359843, 1053605589, 33225756, -524475549, -1455547129, 1190855938, 681961201,
    804471500, -116228849, -15625237, -285519368, 52150281, 990250234, -1292890856, 248439545,
    925630464, 335334369, 16992241, 518899986, -1777407896, 35197122, 282857787, -905706530,
    23790098, 68103927, 653714670, -69539347, -1461067409, -1592658670, 1695484980, 548808400,
    761143767, -767740114, 703321034, 318054448, 1569846, 907397083, -1664749816, 94450436,
    298710788, 804327450, -234554056, -199891236, -671360721, -684222516, 552141181, 239035018,
    -1763318988, 770769408, 47766295, -201265645, 1555387295, -1586817779, 1658395313, 371190578,
    43707891, 366024514, -1354370733, -430977822, -587145156, 790039028, -921574610, 427486913,
    -1245139127, 67207453, -468556237, 50072308, -256812745, -1393617149, 1493166888, 169476309,
    780600042, 302564363, -969915106, -114889490, -299378432, 1605165802, -1591084309, -680586217,
};
static const int PW2_S[16] = {
    220, -144, -32, -148, 188, 173, 47, -81,
    -64, -50, -92, 81, -183, 4, -28, -88,
};
static const int CT2D_W[128] = {
    -218951178, 65145851, -133951496, -687533065, -217447170, -387128069, -82842377, -603382793,
    504100111, 116990697, 34935569, 452787739, -66970120, 669182476, -319098615, -217252077,
    -97907951, 167186435, -101445410, -332575, 484450800, 571471337, -622005775, 33107756,
    433916658, 620227561, 218820826, -299827169, 739642589, -1847578869, -837164313, -279916638,
    -403172882, 81921028, -184214800, -670690571, -17367033, -370614793, -184227840, -536009992,
    569961728, 115805168, -100000238, 503970593, -15984383, 669382914, -167842801, -284362230,
    -81654513, 150473729, -84603678, 33222887, 100076519, 704771042, -588316678, 255136500,
    82444525, 535227874, 101316829, -62394628, 854003165, -1460074754, -1002774512, -1462974759,
    -151385085, 82648308, -32961026, -637201938, -215482117, -486408465, 335865326, -587595799,
    337183737, 50274287, 84482561, 602534433, 5123, 586213645, -368840436, 68158737,
    -64746994, 200739585, -101445917, 16707557, 82000116, 67568597, -588320787, 435886618,
    -69715712, -84541996, 403631319, 504165129, 2132404176, 335151977, 219214022, -250853931,
    -336522507, 81988095, -200665100, -653715468, -66319121, -320803852, 166715386, -974059267,
    252377328, 66060031, -167040763, 637402151, 17043724, 552857860, -284496624, 68486154,
    -97907952, 184028931, -84667936, 16444640, 183574763, 655487199, -370539772, 405083382,
    64696313, 251522015, 571144163, 455340541, 989003236, -288483554, -616508450, -20707381,
};
static const int CT2D_S[32] = {
    51, 50, -290, -176, 27, -878, -501, 175,
    51, 50, -290, -176, 27, -878, -501, 175,
    51, 50, -290, -176, 27, -878, -501, 175,
    51, 50, -290, -176, 27, -878, -501, 175,
};


cbuffer MLSR_Optimized_Constants : register(b1)
{
    float2 inv_size;
    float2 scale;
    float2 inv_scale;
    float2 jitter;
    float2 mv_scale;
    float2 tex_size;
    float2 max_renderSize;
    float2 fMotionVectorJitterCancellation;

    uint width;
    uint height;
    uint reset;
    uint width_lr;

    uint height_lr;
    float preExposure;
    float previous_preExposure;
    uint rcas_enabled;

    float rcas_sharpness;
#ifdef __spirv__
    uint vk_grid_w;
    uint vk_grid_h;
    uint vk_steer_w;
    uint vk_steer_h;
    uint vk_depth_inverted;
#else
    float pad;
#endif
};

Texture2D<float3> r_input_color : register(t3);
#ifdef __spirv__
Texture2D<float3> r_reprojected_color : register(t9);
#else
Texture2D<half3> r_reprojected_color : register(t9);
#endif
Texture2D<float> r_auto_exposure_texture : register(t17);

#ifdef __spirv__
[[vk::image_format("rgba16f")]] RWTexture2D<float3> rw_history_color : register(u1);
#else
RWTexture2D<float3> rw_history_color : register(u1);
#endif
RWTexture2D<float3> rw_mlsr_output_color : register(u2);
#ifdef __spirv__
[[vk::image_format("rgba8")]] RWTexture2D<float4> rw_recurrent_0 : register(u6);
#else
RWTexture2D<half4> rw_recurrent_0 : register(u6);
#endif
RWByteAddressBuffer ScratchBuffer : register(u11);
// NOTE (provider-compatible normal path): official UP dd91d5c2... (like the
// balanced-family common 22379f77...) additionally declares and writes
// RWTexture2D<float> u12 (rw_debug_visualization, R32_FLOAT: per-pixel
// (1-bf) splat, 4 textureStores). Our FFX layer explicitly refuses debug-view,
// so this write is intentionally omitted here and the 12-UAV post root is
// retained. u12 is recorded as intentionally unsupported debug-view output;
// every normal-path output (u1/u2/u6/scratch) is proven byte-exact.

// Colorspace transfers (apply/remove SRGB/PQ + the MuLaw pair with its
// NON_LINEAR identity branch). Same vendored copy the PRE kernels already
// compile against (byte-identical to the SDK header bar `#pragma once`), so
// no SDK include path is needed. The LINEAR arms below reproduce the previous
// hardcoded expressions exactly, so the shipped cs0 blob is unchanged.
# include "../reimpl411/ffx_fsr4_gpu_colorspace_common.h"

// UP: DW tail is plain (>>7,+63) (common rq256 was (>>8,+127)).
int rq_dw(int v) { return (v + 63 + ((v >> 7) & 1)) >> 7; }
// UP: PW1 tail is ReLU+(>>8,+127) (common rq128relu was (>>7,+63)).
int rq_pw1_relu(int v) { v = max(v, 0); return (v + 127 + ((v >> 8) & 1)) >> 8; }

// SDK ApplyMuLaw(x * exposureValue) with the FFX_MLSR_COLORSPACE composition:
// the LINEAR arm is the exact expression the shipped cs0 blob was built from.
float3 ApplyMuLaw411(float3 x, float exposure)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x * exposure, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return max(0.1174f * log(1.0f + 150.0f * RemoveSRGB(x * exposure)), 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return max(0.1174f * log(1.0f + 150.0f * RemovePQ(x * exposure)), 0.0f);
#else
    return max(0.1174f * log(1.0f + 150.0f * x * exposure), 0.0f);
#endif
}

// SDK RemoveMuLaw with the same composition (identity for NON_LINEAR,
// re-encode for SRGB/PQ). LINEAR arm = the shipped expression verbatim.
float3 RemoveMuLaw411(float3 x)
{
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_NON_LINEAR
    return max(x, 0.0f);
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_SRGB
    return ApplySRGB(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#elif FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_PQ
    return ApplyPQ(max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f));
#else
    return max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f);
#endif
}

[numthreads(256, 1, 1)]
void FSR411_UP_ENTRY(uint3 DTID : SV_DispatchThreadID, uint3 GID : SV_GroupID, uint3 GTID : SV_GroupThreadID)
{
    FSR4_VEGA_ZERO_INIT(GID);
    uint gx = GID.x, gy = GID.y;
    uint lane = GTID.x;
    uint x = (gx << 4) | (lane & 1u) | (((lane >> 1) & 14u));
    uint y = (gy << 4) + ((((lane >> 5) << 1) | ((lane >> 1) & 1u)));
    int ix = (int)x, iy = (int)y;
    int w2 = (int)width / 2, h2 = (int)height / 2;
    if (ix >= w2 || iy >= h2)
        return;

    // ---- depthwise 3x3x16 -> 16 (tap-major: tap = ky*3+kx) ----
    int acc[16];
    [unroll] for (uint f = 0; f < 16; f++) acc[f] = DW_S[f];
    [unroll] for (uint ky = 0; ky < 3; ky++)
        [unroll] for (uint kx = 0; kx < 3; kx++)
        {
            int tap = ky * 3 + kx;
            int lx = ix - 1 + (int)kx, ly = iy - 1 + (int)ky;
            if (lx < 0 || ly < 0 || lx >= w2 || ly >= h2)
                continue;
            uint addr = (uint)((iy + (int)ky) * ((int)FSR411_ROW_FULL) + (ix + (int)kx) * 16);
            uint4 d = ScratchBuffer.Load4(addr);
            uint vs[4] = { d.x, d.y, d.z, d.w };
            [unroll] for (uint ff = 0; ff < 16; ff++)
            {
                int b = tap * 64 + ff * 4;
                acc[ff] = FSR4_DOT4_I8_BOTH(vs[0], DW_W[b], acc[ff]);
                acc[ff] = FSR4_DOT4_I8_BOTH(vs[1], DW_W[b + 1], acc[ff]);
                acc[ff] = FSR4_DOT4_I8_BOTH(vs[2], DW_W[b + 2], acc[ff]);
                acc[ff] = FSR4_DOT4_I8_BOTH(vs[3], DW_W[b + 3], acc[ff]);
            }
        }

    uint conv_result[4];
    [unroll] for (uint f2 = 0; f2 < 16; f2 += 4)
        conv_result[f2 / 4] = (uint)pack_clamp_s8(int4(rq_dw(acc[f2]), rq_dw(acc[f2 + 1]), rq_dw(acc[f2 + 2]), rq_dw(acc[f2 + 3])));

    // ---- pointwise 16->32 + relu ----
    int r_out[32];
    [unroll] for (uint i = 0; i < 32; i++) r_out[i] = PW1_S[i];
    [unroll] for (uint j = 0; j < 32; j++)
    {
        int b = j * 4;
        r_out[j] = FSR4_DOT4_I8_BOTH(conv_result[0], PW1_W[b], r_out[j]);
        r_out[j] = FSR4_DOT4_I8_BOTH(conv_result[1], PW1_W[b + 1], r_out[j]);
        r_out[j] = FSR4_DOT4_I8_BOTH(conv_result[2], PW1_W[b + 2], r_out[j]);
        r_out[j] = FSR4_DOT4_I8_BOTH(conv_result[3], PW1_W[b + 3], r_out[j]);
    }
    uint relu_result[8];
    [unroll] for (uint i2 = 0; i2 < 32; i2 += 4)
        relu_result[i2 / 4] = (uint)pack_clamp_s8(int4(rq_pw1_relu(r_out[i2]), rq_pw1_relu(r_out[i2 + 1]), rq_pw1_relu(r_out[i2 + 2]), rq_pw1_relu(r_out[i2 + 3])));

    // ---- pointwise 32->16 + residual (raw int acc, float add) ----
    int c3[16];
    [unroll] for (uint i3 = 0; i3 < 16; i3++) c3[i3] = PW2_S[i3];
    [unroll] for (uint k = 0; k < 16; k++)
    {
        int b = k * 8;
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[0], PW2_W[b], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[1], PW2_W[b + 1], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[2], PW2_W[b + 2], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[3], PW2_W[b + 3], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[4], PW2_W[b + 4], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[5], PW2_W[b + 5], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[6], PW2_W[b + 6], c3[k]);
        c3[k] = FSR4_DOT4_I8_BOTH(relu_result[7], PW2_W[b + 7], c3[k]);
    }
    uint4 rd = ScratchBuffer.Load4((uint)((iy + 1) * ((int)FSR411_ROW_FULL) + (ix + 1) * 16));
    uint packedVss[4];
    [unroll] for (uint i4 = 0; i4 < 16; i4 += 4)
    {
        float4 a = float4((float)c3[i4], (float)c3[i4 + 1], (float)c3[i4 + 2], (float)c3[i4 + 3]) * 9.765625e-04f;
        float4 b4 = float4(unpack_s8s32(rd[i4 / 4])) * 6.25e-02f;
        int4 q = int4(round((b4 + a) * 16.0f));
        packedVss[i4 / 4] = (uint)pack_clamp_s8(q);
    }

    // LoadExposureValue() is LINEAR-only: every other colorspace returns 1.0
    // (ffx_fsr4_upscale_resources.h:187-197) and never reads t17.
#if FFX_MLSR_COLORSPACE == FFX_MLSR_COLORSPACE_LINEAR
    float exposure = r_auto_exposure_texture[int2(0, 0)].r / preExposure;
#else
    float exposure = 1.0f;
#endif
    bool convert = (rcas_enabled == 0);

    // ---- CT2D 2x2 + epilogue per output px ----
    [unroll] for (uint pk = 0; pk < 4; pk++)
    {
        int2 off = int2(pk & 1u, (pk >> 1) & 1u);
        uint2 tid = uint2((uint)(ix * 2) + (uint)off.x, (uint)(iy * 2) + (uint)off.y);

        int ct[8];
        [unroll] for (uint ch = 0; ch < 8; ch++) ct[ch] = CT2D_S[pk * 8 + ch];
        [unroll] for (uint ch2 = 0; ch2 < 8; ch2++)
        {
            int b = (pk * 32 + ch2 * 4);
            ct[ch2] = FSR4_DOT4_I8_BOTH(CT2D_W[b], packedVss[0], ct[ch2]);
            ct[ch2] = FSR4_DOT4_I8_BOTH(CT2D_W[b + 1], packedVss[1], ct[ch2]);
            ct[ch2] = FSR4_DOT4_I8_BOTH(CT2D_W[b + 2], packedVss[2], ct[ch2]);
            ct[ch2] = FSR4_DOT4_I8_BOTH(CT2D_W[b + 3], packedVss[3], ct[ch2]);
        }

        float4 rec = float4((float)ct[0], (float)ct[1], (float)ct[2], (float)ct[3]) * -0.00048828125f;
        rec = 1.0f / (1.0f + exp(rec));
#ifdef __spirv__
        rw_recurrent_0[tid] = (float4)(half4)rec;
#else
        rw_recurrent_0[tid] = (half4)rec;
#endif

        float4 filt = float4((float)ct[4], (float)ct[5], (float)ct[6], (float)ct[7]) * 0.00048828125f;

        float corr = (exp(filt.x) - exp(-filt.x)) / (exp(filt.x) + exp(-filt.x));
        float sfx = 2.0f / (1.0f + exp(-filt.y));
        float sfy = 2.0f / (1.0f + exp(-filt.z));
        float sfx2 = sfx * sfx, sfy2 = sfy * sfy;
        float cc = (corr * 2.0f * sfx) * sfy;

        float2 lr_f = float2(inv_scale.x * ((float)tid.x + 0.5f) + (jitter.x - 0.5f),
                             inv_scale.y * ((float)tid.y + 0.5f) + (jitter.y - 0.5f));
        int2 lr_i = (int2)round(lr_f);

        float3 up = 0.0f;
        float tw = 0.0f;
        [unroll] for (uint dy = 0; dy < 3; dy++)
            [unroll] for (uint dx = 0; dx < 3; dx++)
            {
                int2 p = lr_i + int2((int)dx - 1, (int)dy - 1);
                int2 pc = clamp(p, int2(0, 0), int2((int)width_lr - 1, (int)height_lr - 1));
                float xd = ((float)(uint)p.x - lr_f.x) * scale.x;
                float yd = ((float)(uint)p.y - lr_f.y) * scale.y;
                float t = xd * (xd * sfx2 + yd * cc) + (yd * yd) * sfy2;
                float g = exp((-0.5f / (0.47f * 0.47f)) * t);
                tw += g;
                up += ApplyMuLaw411(r_input_color[pc], exposure) * g;
            }
        up /= tw;

        float bf = 1.0f / (1.0f + exp(-filt.w));
        float3 reproj = (float3)r_reprojected_color[tid];
        float3 res = up * (1.0f - bf) + reproj * bf;
        rw_history_color[tid] = res;

        float3 final_color = res;
        // Stock shape (container f5c9eaf26bba): K-scale INSIDE max; max-then-scale differs by 1 ULP at rounding boundaries.
        if (convert)
            final_color = RemoveMuLaw411(final_color) / exposure;
        final_color = clamp(final_color, 0.0f, 64000.0f);
        rw_mlsr_output_color[tid] = final_color;
    }
}
