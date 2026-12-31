"""Pins checksums for applied Dataset Store and Presentation Store migrations."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as dataset_migrate

_DATASET_STORE = {
    "0001_bootstrap.sql": "6382bf44a1515ebe8be8a13c0ba4a7c2ebacc326d180a63dcae3fe98f2cf62e3",
    "0002_spec_registry.sql": "e72f23e04816b2e42712825d50ce8067aad284dbe540dab1f54b54d405ab9a55",
    "0003_artifact_inventory.sql": "9d7ea2130f5fc313a60917f338a72d3830c4852a32ad7704a1cdfa26167d3f65",
    "0004_version_records.sql": "7e3ab50a1ed75381cac47e75597d9c1641b668e22016742778e975e9b47bb7e7",
    "0006_version_revocation.sql": "4d15d9a90cc70df2cd071905109a3570cf08b3db9e8e54521666d1b0b6540672",
    "0007_artifact_references.sql": "a45c004a5f244a803f2a48969251351fdb82643764102031cfe446d21f2ba51e",
    "0008_artifact_location_tier_index.sql": "cd4f9d4e6e3d3e5fde416ba01e2391881c0330abc512cae3be7840189b794b70",
    "0009_subject_head.sql": "94342427fa7c85a217bc642d5aa723a3bb55649368db6237b699cdf586e24d5e",
    "0010_version_record_base_content_version.sql": (
        "75347f11aca60c3ce3f5be55c199bd04b4bdbd6c505001c22034c735ae6ba122"
    ),
    "0011_operation.sql": "0ea3f98f5cf405c36120173a524a30c7114c32d3a0abb45b8285fd05dad43460",
    "0012_worker_role.sql": "e4757f6042eebbcc4ab4bd127662faf542678255442bed18240f3ab3b2a4187a",
    "0013_operation_retryable_and_index.sql": (
        "c4b98ac9488b950f6ea5f51878fd41848844ef37411c70d3a303ff633c9965db"
    ),
    "0014_operation_dispatch.sql": (
        "0659559bebeff2cc61f4e1d430a1462b89725039193d46c217a02fe96c263a22"
    ),
    "0015_operation_origin_catalogue_build.sql": (
        "77adc60b13c6366dadf07b0f8b62d8dd179681970523c5b1dce78c51f94fe0b8"
    ),
    "0016_operation_refusal.sql": "3325dd126a53987bb850cba5588608e3d927065c99d247fa1dab6206fe06656e",
    "0017_trace_conversion_entries.sql": (
        "bed95a224cbd9edd4fcc6705d27b5c66a561b2fa2890104dbd2ecdc18be0e7f0"
    ),
    "0018_backfill_prepared_at.sql": (
        "22818fa8bfb477d7cddef422f2ba4451b7d1ac7cdd9e46521ddc0c20b941f571"
    ),
    "0019_backfill_prepared_at_after_deploy.sql": (
        "23e98a7de77f639c997f7268dfd2398cedd3fda15fdc837b1aa81bf1aa7556d3"
    ),
    "0020_trace_conversion_entries_after_deploy.sql": (
        "0f0219d5438f2a20e929eda90dbdd5c94c9ab77596fec406a3e6c95eb0ebb254"
    ),
    "0021_drop_collections.sql": (
        "9aa7182f4a1b6ed1087cb72086c0aac644072573f1214a3653c1b89b91991e84"
    ),
    "0022_drop_null_collection.sql": (
        "1ad07c270360607f2f58904689894c140351404dbc20961218329af91f78257f"
    ),
    "0023_frame_recipe.sql": "886f346dd6db7d28dc72a320c2c5341406a877a9652b867b85902bc77bda17a1",
    "0024_operation_attempt_fencing.sql": (
        "eeb8ca879e64dc227e6eb72bf2103882ece76062fd8d753010bb20dc41f2a0e4"
    ),
    "0025_artifact_location_renewal.sql": (
        "f97466368768f08f1d82dafc15f6097edc999a5ef6689d158ef68dbba80861b9"
    ),
    "0026_artifact_reference_principal_label.sql": (
        "ee43e91445a16733facc8f00c13e6cf87ff218c609a561d296a154875745c7fe"
    ),
    "0027_materialisation_record.sql": (
        "4b9c3aa5168ce4532d49e1ea08fd88ee7e11f08817a5ee6f8f1f32528edfa23b"
    ),
    "0028_spec_alias.sql": "12ee2155239debed4f52725dba93b34af47142b53497a5022891a796bbec80d2",
    "0029_version_record_frame_grammar_version.sql": (
        "58e5fa6d931cfd4ba9131e10362aeb0631137f9041be4a2bcaaa814179151aee"
    ),
    "0030_version_record_facts.sql": (
        "ae645ef718676d96331267fc434a549f2157f240d3a48bc07a408e5e6dd8dfcb"
    ),
    "0031_version_record_facts_backfill.sql": (
        "b696e9b578ddb15aafccd1d567e4cc4440a47b1a2d0d7de91595f15acadd81f0"
    ),
    "0032_operation_confirmed_at.sql": (
        "9daa6be37ff91df3c06e49a633b4c8ee81c804025d725f4c0a67ce66d2f76227"
    ),
    "0033_output_profile_party_kind.sql": (
        "cb2b22abcc784b65e46c9d3ec21163ca218a2a6a0f94d29af8a70110c1c6ac32"
    ),
    "0034_description_record.sql": (
        "f30ecafdf90bfee3885f279884c92a5abe0e1c3b036ef7f27bb086dc72031336"
    ),
    "0035_strip_backfilled_documentation.sql": (
        "3384412073a9b99370a0bae3e7452cc951e5fbaf5353051a25a87da10ba7f418"
    ),
    "0036_version_record_continuations.sql": (
        "034edded49a5cc08f3c5c55c65d1523b618d896332d598e333a02fca40336511"
    ),
    "0037_version_record_recency.sql": (
        "6c9fe2aeeacc2ddc0be5972b4ae6ecab59bf2db0a36c0478f5d68000344ff7e8"
    ),
    "0038_version_record_frame_summed.sql": (
        "7236772faed0ec1328386a75b87a8ca85a18374b0e6affabf93d590478129664"
    ),
    "0039_caller_allowance.sql": (
        "f157414916f3846f52c50569bcf6b5c550bed67e123ec160b0cacc3024f0b706"
    ),
    "0040_caller_allowance_budgets.sql": (
        "29c6abfdfae3f078aa2f1d1de79cd745e116aca295707629567ccfa54938bbc7"
    ),
    "0041_analysis_answer.sql": (
        "f2868dc1a5d525e7d1d37415e53f339f649a9ae967e86a2ce285a94e0115df99"
    ),
    "0042_caller_allowance_card.sql": (
        "7f335403d0d671153813264b2c08db2d068d4d95d238e352f0c1c0dbf58ddb06"
    ),
    "0043_frame_recipe_superseded.sql": (
        "843d61b2c7134461b4846f3add608461b22e6cb7368452cbfe23b16be919d9f2"
    ),
    "0044_export.sql": ("9678288ce977ce82d4accb1778bf65e383faa1b72d23c1b53469fc59ee2c3e79"),
    "0045_copy_claim.sql": ("2c490124414409610278f2d05081f768af1f78898b0b625c8f528f82fe57e736"),
    "0046_head_family.sql": "a0cf451cf35cb6890e8e934585a8568d8400f781e983662a0f2c336b40159840",
    "0047_version_artifact_head.sql": (
        "233a4198dca56d1ce4e1afee2b0ee0184a9476847bef8e6bd564cd93969a657e"
    ),
    "0048_version_record_incomplete_after.sql": (
        "b9890106780f877323f33692e4ce86c66c94a82c2794b1e2e7b0763ff000367c"
    ),
    "0049_version_artifact_head_code_index.sql": (
        "cb82b1e2196065c42ee473da4b9c2252d9b7ed746f8451cdcfa51c0002b6726c"
    ),
    "0050_version_artifact_head_read_at.sql": (
        "3febac15a8fb771fc270ca40d58c0fddd7256b475481ff37a78aeee3ac61a23d"
    ),
    "0051_operation_submission_attempts.sql": (
        "1ed11e731b38dcb53ea578b2140b2024d70a2040a8d06ced4170b3dea0decdaf"
    ),
    "0052_frame_run_warning.sql": (
        "50467aad4e6317024b6309fdc5add62ea2ea0edffe11f6105c043407ccd3304e"
    ),
    "0053_frame_recipe_preimage.sql": (
        "7cfd6b07d8179d6185c55be2ef0118e41fd1dd099a37bee628d8830149a93b78"
    ),
    "0054_reference_gate_reader.sql": (
        "6c6ac863af2791c072a6bc647a672eb7eb23ec7f79caf40186aa08402ee56c12"
    ),
    "0055_version_artifact_move_facts.sql": (
        "1340c0bfcc556c8035734db5d1c0973547cb4351b9ab2c0a3f3a7158240d4fec"
    ),
    "0056_analysis_answer_facts_basis.sql": (
        "e225777e7ce8f757e1bdc42ae72829b6992ae952ac9ab6a05d9fdc0e5e913197"
    ),
    "0057_version_root_reads.sql": (
        "164ec39a08b20c6daf35a83524507655b2fb4cc823b30aefaeb02fb24347921b"
    ),
    "0058_version_record_labels_incomplete.sql": (
        "17018d7420c8af9d5d860033f14a904ad142ac34ea2b0cbadf7e907d6ec5e7e5"
    ),
    "0059_move_facts.sql": ("72ff87e36b903ca47b65e225f1f1755cf5f40755adbd405d4a63feae006254ff"),
    "0060_frame_run_warning_reporter_count.sql": (
        "ad5781f0186d79e2a11d582a63eb53cc4d34cf218dd9b192caa713392bae1fad"
    ),
    "0061_rendering_name.sql": ("b7042295334e2aa09bebc8082796c696bcf522d7c825d4d7f480428af5d47646"),
    "0062_version_record_reporter_policy_key.sql": (
        "41e6ad5bf552b5786422bfbe43ce3938aa9b5526c58533d67080fa2587412875"
    ),
    "0063_version_record_missing_year.sql": (
        "78af8231149b5226beaff3fea6e7d780a7105ca71dd0c9e381a1125d55ca1f5d"
    ),
    "0064_file_read.sql": ("e9a222ba6a5e4de2734f12ee8c050ee9c62fc69abb569fecb0cc1422f59e46fe"),
    "0065_operation_resume_state.sql": (
        "3d62f147f72da8b6cc7aa428a86eafdb2790b408e44536f8ac46acc574dd7acd"
    ),
    "1001_reference_gate_registry.sql": "83d1abbf28335b2f286bd0c2593adf9eac60c8fd66f0e32b3c1ef938cc6fae79",
    "1000_memo.sql": "f8b08ee886a4a49a277c28d59816b4cb03e58d257da9cda72d11f1be42db33c8",
    "1002_v2_versions.sql": "3a03abadc6a11440eefb48ab96e9c8722c6d1d2a3e754b451632fd4e328e7609",
    "1003_v2_jobs.sql": "e619632a6bcc7fa6f4951481f91f00f93efff4f398ce3433d4b9d2bd5ec07ad5",
    "1004_memo_definition.sql": "408c80c7d0ff46f6a0787cb996a26a9302ed93e82ece2bc9506640dae62ebf25",
    "1005_v2_file_jobs.sql": "67937918f7572dfd56bf6f05e08b49e8c72a1c690db3ce0e8b9321d4de2e0e30",
    "1006_v2_head_source.sql": "7c0571eab677172f361a0037d1b2ccc26380ccd61d1292d47054a1336af92a8a",
    "1007_v2_version_release_nullable.sql": (
        "866fb4afb6e0dfd81b7d0cd1f4b8205f789bbe7c305cfbd32feafffbc1fc9481"
    ),
    "1008_v2_pass_jobs.sql": "023d851b52fbe06794f4538a94cfe8945e19ab627db5b1ce93033279c04d4d95",
    "1009_v2_job_waits.sql": "a78b6c5e84744ea1b8008d460c8ff43aba4b364d6e90d140972bf01035019fc9",
    "1010_v2_dataset_backfill.sql": "b3b413137e2892b7abb8ded862d0cd19331bd37ff723e5c42dab85812127a0b7",
    "1011_v2_pinned_version_map.sql": "b2f4a38bbbfd644bf5e7fd7a7c618747eeb8cc6938c276053a08cddf4970b7d3",
    "1012_v2_withdrawal_purge.sql": "12ec4b1f582ba7a6293c0258716b216623482c57b57d15fd0b032742a1cca9a0",
    "1013_v2_hold_charge.sql": "e5fd5c5f87641c45b3cc1a585637160223b694e0545648e0c34d631ca056e057",
    "1014_v2_ops_proof.sql": "8918cee6dd636e57a835ec7403ccb16535d53f649b6b72fa146bbd89f72872b6",
    "1015_v2_head_activation.sql": "a33efa7ed9bcafd29afc5372efa14529f9c68089723a760c6a5dc52eb8332bc3",
    "1016_v2_id_map_pinned_move.sql": "e6cff701257f8272afa82b37b52e52d7727dff7b77d9cf62fb9e312d21c51db8",
    "1017_v2_version_write.sql": "49e33a9ad52342a8e893411976e1f5469a355f0b510fa6b9b3aa01193e71208d",
    "1018_daily_count.sql": "970649cfef990c268f47c53d08fb17be587bb789b97f1e2702e0d1608a72ca76",
    "1019_held_id.sql": "e3d2a1be6c8fe97187ab43e01229e13c7daa0ad74636f69e5b5f8a19eeb5008e",
    "1020_v2_component_settlement.sql": "b4aaf8319fc34a258014f0fbd4609c277b40e8924e63cf473cf9ac22060a00d7",
    "1021_v2_live_components.sql": "a04515486471845848b7ab1f9f8808e252539d82b3fa4579d546730517fc4f1a",
    "1022_daily_count_reserved.sql": "9583c90f417e67f2519b700d616378415e7605f5446d76451f49f672fc2dfe98",
    "1023_v2_version_stored_facts.sql": "d1889db2bb9375eebe61b7f698670de6fdf6e3b6d90e3758a6d4ac08290289f4",
    "1024_v2_version_unmarked_facts.sql": "c65d939f834a72e68f30fafcd12f8da5566bfde383612154fbbfd0d5a4af03cf",
    "1025_v2_version_rows_digest.sql": "c1401a7e22c41df6f4879f6c25d24d557c529e26675207c35e11162771c30766",
    "1028_reference_gate_pinned_map.sql": "2f98116e75208f50d83e66e87c82a6dc88cc3213660c75f6a605c2d143fcf0be",
    "1029_v2_dataset_block.sql": "8867e91bebdf21cf0f0a37f5026fc93c0bc945f3eaa7e6f9ed7ba8507219f441",
    "1030_v2_head_scope.sql": "3766e6c23023e5b95dd574f8618185bbf57ff924c9e122c63e7a33a13ccb36d3",
    "1031_capped_place_list.sql": "4b33c31449ca0594708a9a08848c04f47b30e8bf4bb98fa168f0702d3ba4f645",
    "1032_v2_takedown_cause.sql": "9cd59e571a0f3a536ae771fb83b8104df17d7284660f3202517a22957271bb61",
    "1033_v2_head_refused.sql": "f38a6d271b2e9bf566621c681340c742f7e8eeb6f4e1df60f46e05f01b00c381",
    "1034_v2_version_data_built_at.sql": "4364d6df4bff5bdb192b1080521739fd66d15ec0ffe9a7c72f719f58d14c2f64",
    "1036_v2_dataset_block_content.sql": "befc3acecb489c05b44bba47f3783b1dec5af8048ec0077833d05ee405ff45e2",
    "1037_v2_version_description.sql": "97e6400bdfb215baf7b6c73ce02547cba9e06ceb9141e2ed0a89386d11b128d3",
    "1038_v2_takedown_indexes.sql": "2d693b90501fd59f6ee4b484c8a95e32e5eb8c5915932ffe938e5b13cda2bd4b",
    "1039_v2_version_facts_form.sql": "b751b661e0dab5a5f1dbda05eb8086fedd9f1c024e58ba2e4ebc61a312bdea54",
    "1040_v2_withheld_rows.sql": "f8197906dab8af67e63aeaf1d900acbbf8634798e7404a50e747924a82c15772",
    "1041_daily_count_call.sql": "c054cf0f9de894e4d0b9bcc706f9abde757c5bd629d700b842b82964c2e2871a",
    "1043_v2_version_rows_digest_required.sql": "d060af5385aded9df2a564897e480f8eca4b87ad6039ec9ca6c5540d57ee931e",
    "1044_v2_takedown_search.sql": "bfa08013ab01b5d452325a5cf73d7d7baecb8cb1d5dc27f6aed4dfa4b644d71a",
}

_PRESENTATION_STORE = {
    "0001_bootstrap.sql": "360fc23a1adc6f9f35229e5bd31b747a04083e4da2ff2fcad86929b5f26834c7",
    "0002_composition.sql": "a211e9c70d0e3db1188d51498e9155650dfb15e9b85ea7584cae6cd0645856f0",
    "0003_component.sql": "02f701d84f97212e2a53101cc4b428accf4e62602e1b6b83b323d0e6afcd67a7",
    "0004_draft_lease.sql": "801d6647f3dbf31b0249550ba95ea9b416057b3d5a37b91ed971f31bc1ebaeff",
    "0005_series_coordinates.sql": "7dd2ce59d4d405c5b0cd6440d77ef821f7f505743ce60534bbefa25748261a9e",
    "0006_bar_chart_axes.sql": "cea9ffe83879926a71d953004e1fdb1b1266332778aa0f99da12f55d0dae82a8",
    "0007_write_token.sql": "57f570237d6b957aad0ffc89152d75be7b104cfac8c537cef9be4e6094e184ae",
    "0008_idempotent_create.sql": (
        "2427bbee8b7452a791abd180c1d4c62d122cc335370f1b1151b46cc11abd4d76"
    ),
    "0009_drop_draft_lease.sql": (
        "396cb5bd69724e41eaef57fe31ff613cc41397b84372e30bed261a83e1e41b10"
    ),
    "0010_revision_formatter_profile.sql": (
        "41bac2559d6a5999ff756cf65e3e73133240fa0b463e0465f53becd445134b48"
    ),
    "0011_revision_frame_rendering.sql": (
        "b21ecec09c539424a9771d592ee9cc8acec695b1eebb7616b01118b7f40325dd"
    ),
    "0012_share.sql": "af08f2b8183f5347fca21e7b4392adfd88161a854587c40cb7eef3fc6b134a51",
    "0013_share_slot_check.sql": (
        "e016def5442e46ed88a276ed0a8a21b46c8293f60add7135b8802a796735a3ac"
    ),
    "0014_share_slot_next_check.sql": (
        "65eb5bf176ffeaac8e951e0f5f076cd2a169c201d25653f4ed3aa88f60fe3ac0"
    ),
    "0015_share_create_token.sql": (
        "aed4d316afc7180b4b8491ec7f161a708d231805643ca1bca66d7e432a6730f3"
    ),
    "0016_share_slot_check_claim.sql": (
        "1b59cb708b9acedc7ade57cebde3210accc38be5fc7adb2014512e4fbd705d8c"
    ),
    "0017_served_frame_timeline.sql": (
        "2200d61d92e1b9d02a88c43c525f96c90a404caa23967b6388de2ca1c70282a1"
    ),
    "0018_served_frame_share_newest.sql": (
        "58bb4fe9e55208ca901d002654c9d59dcdeafde3730d1ab57204f1cc049883fd"
    ),
    "0019_served_frame_slot_frame.sql": (
        "ac6e833587f6f892a250504e8c59eff18010eb98871ddf026ebbbc9fd7099a27"
    ),
    "0020_multi_card_share_to_canvas.sql": (
        "f227e140bf703911fe1ec9bee13a22f500039445a33057a29a82a0be6f376bdc"
    ),
    "0021_reference_gate_reader.sql": (
        "c6d72c8a20d25769e10b9d02fcb3661cb871550c535760eb72e344c0f0fc0549"
    ),
    "1000_v2_component.sql": "c66e62e1e813f4551d99a0a450f7eb9b78860adeeba84c4182c162fa2b81b53a",
    "1001_component_write.sql": "0c38a4d0ea3d679392c4bef269d5ae59b2ab75bef38d7639a4636d4a8213365b",
    "1002_v2_component_map.sql": "888fc68c0e04def436e327d1b2aa65ab4baf0f370c85daaf33ce16df5da07e77",
    "1003_component_withdrawal.sql": "9c7e602d41591aede572a86b0640c91ca99885bb1f378dba61c111c86e049cb8",
    "1004_component_mapping_cursor.sql": "99ef92b1f1e7d6f654452f748986ca62b5673af2baf0e5baba21067c17805f8b",
    "1005_citation_kind.sql": "fcb8e2d9666742f3ec6f574941f44d787e79117bdc13ed2ba94a5bb449c52b39",
    "1006_citation_kind_cite_flags.sql": "bcc284884b1191d1fb6ae7aee6702e81dcca8e69296cba783c30278318c8755a",
    "1008_operator_withdrawal.sql": "3e4281db1a039f55a16d60c8c0106c06718fa64ac1b9f89d56e68545fa78cdf6",
    "1009_component_intent_fill.sql": "b79e03f3d5fbfa6c636e44a3655babf904230a6b54872d860ba9ee4e64fbbd5d",
    "1010_v2_share_code.sql": "ff8266aef2bd584be622b8c31eb6c33b9f2927818f0d27c2c76c576e733b3e3c",
    "1011_erase_account_text.sql": "ee2fefb9aaa82290245c4a4f1135f78710a3074a93443f3b9471ae407aef2dd9",
    "1012_erase_taken_down_text.sql": "cc7fd501a3238d7822c32d75407e832368735cb24bdaaab456aa2def6aeac272",
}


@pytest.mark.parametrize(
    ("directory", "pinned"),
    [
        pytest.param(dataset_migrate.MIGRATIONS_DIR, _DATASET_STORE, id="dataset_store"),
        pytest.param(
            presentation_migrate.MIGRATIONS_DIR, _PRESENTATION_STORE, id="presentation_store"
        ),
    ],
)
def test_every_migration_file_matches_its_pinned_checksum(directory: Path, pinned: dict[str, str]):
    on_disk = {
        path.name: dataset_migrate.migration_content_hash(path)
        for path in dataset_migrate.discover_migrations(directory)
    }

    assert on_disk == pinned


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param(dataset_migrate.MIGRATIONS_DIR, id="dataset_store"),
        pytest.param(presentation_migrate.MIGRATIONS_DIR, id="presentation_store"),
    ],
)
def test_no_two_migrations_share_a_number(directory: Path):
    """Migrations apply in filename order, so two branches that each add the next number would
    apply in an order neither was written against. Each number prefix names one file."""
    by_number: dict[str, list[str]] = {}
    for path in dataset_migrate.discover_migrations(directory):
        by_number.setdefault(path.name.split("_", 1)[0], []).append(path.name)

    assert {number: names for number, names in by_number.items() if len(names) > 1} == {}
