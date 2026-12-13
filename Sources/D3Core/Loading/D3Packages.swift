// D3Packages.swift - the pinned files of every ported d3 package (generated: Scripts/reference/make_packages.py)
// Copyright 2026 Vincent Gourbin
//
// Revisions from the Hub on 2026-12-12; sizes and SHA-256 from the Hub's LFS metadata or the files themselves.

import Foundation

extension D3Package {
    /// vllm-sr/d3.1-nano: 2B, prefix_bidir (state once), 4.4 GB.
    public static let d31Nano = D3Package(id: "d3.1-nano", revision: "2235850e24a41221d669e87578e87f845dd3388b", summary: "2B, prefix_bidir (state once)", lowestBits: 4, files: [
        ("config.json", 2910, "fc28f2b3e4d92e6712d85c88ac1162c7809b9c22ce0ca0bb140f8dc81c897cbc"),
        ("decision_config.json", 5489, "16ec2c9cff76ad82f7f0ac835ffa668105f7a7fa949149e92d58c77c5416eb95"),
        ("tokenizer_config.json", 16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 13463, "e32817a14ebed609f35c98492416c68df1159c82dc82fb78ce9d1284bf5c3b8b"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 1388, "b893fc52c0aeef877608d46c9b10f687edf08606e3ab518d176c95c4ddc2cdff"),
        ("readout.safetensors", 2_089_040, "b7a500ca640cbb6d4b9a8862f9ccf5e4aa64f1d2169b9dc6b7fee3dbb4a8d971"),
        ("model.safetensors", 4_426_555_160, "93d72e7e2862a488b4950ecc668782cd2da48b196ee514ae1aa3c173fee2e4ef"),
    ])
    /// vllm-sr/d3-edge: 0.8B, 12 layers, noncausal, 1.2 GB.
    public static let d3Edge = D3Package(id: "d3-edge", revision: "bee5e872f75b9c5d1405767bf244a6948b95c0af", summary: "0.8B, 12 layers, noncausal", lowestBits: 8, files: [
        ("config.json", 2572, "5e529d9aea2f8d387750acf5b02cc32a47d7e87dc65d6d008fba98e5d15acc4d"),
        ("decision_config.json", 5504, "30b6095b945d5a93697868afdf9be9123ea892085fbaff3078112c48da20dc6b"),
        ("tokenizer_config.json", 16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 11428, "3bae8989a6feb36a66bf4d8c44112dc63199d0dc69f564dc895fe368b1e08e59"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 106, "0e7694dee1927d83b3637be7a8f989b941ebd884dd40767b995c7adee484789b"),
        ("readout.safetensors", 1_044_560, "de33d5dc795bbd77168e40bfadc340cca9b9f163b88744c10e1a788f4e166d3d"),
        ("model.safetensors.index.json", 25448, "7d3951baba643a2c4fe2263d8602ef37b1c1f804b58949a5469449da6a588b03"),
        ("model-00001-of-00001.safetensors", 1_188_677_968, "91bb8618450a7f628f1432bbced76bc19ee7346c93d191a228fdd33c25a57a9d"),
    ])
    /// vllm-sr/d3-lite: 0.8B, noncausal, 1.7 GB.
    public static let d3Lite = D3Package(id: "d3-lite", revision: "6c01fba14e74f63b70e1ef442b0b6d1b934339d5", summary: "0.8B, noncausal", lowestBits: 8, files: [
        ("config.json", 2884, "a9071195384e1fc2c68f9fe0fae007a22182ab77eb14fe8228a1a24b37d3cee9"),
        ("decision_config.json", 5504, "30b6095b945d5a93697868afdf9be9123ea892085fbaff3078112c48da20dc6b"),
        ("tokenizer_config.json", 16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 11428, "31f0ff94ff26619c0a063ccac803edcfe34c56c92e5c9c50b703b62893f125dd"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 106, "e7fecd68cfb3c894924d48c642230cd2b96d3cf03ecc13907f5bcc55d52f3a9f"),
        ("readout.safetensors", 1_044_560, "fe11cfac5c79b6a83e35b707581b1260214279bb22b003c215c62719186ef629"),
        ("model.safetensors.index.json", 41066, "d2ff81f32fc8ad51c20e3b76abf1689da6246280dad39be981567c7b4367f668"),
        ("model-00001-of-00001.safetensors", 1_706_027_688, "ca6222dbf2b72899ae45580ed84d26d1f0e69a8de212edda295072000e34a4c2"),
    ])
    /// vllm-sr/d3-nano: 2B, noncausal, 4.4 GB.
    public static let d3Nano = D3Package(id: "d3-nano", revision: "8198c9f763b046605b2f4827b4999971fa2c92c4", summary: "2B, noncausal", lowestBits: 8, files: [
        ("config.json", 2885, "9caa6ab8956c859c3852328dda6322893a18b30826d3916db91d938d6c74ac4f"),
        ("decision_config.json", 5502, "9175a0f42d5886def9c8429fdf8b0be58a3c97d106b94520e2ac38fe326302bf"),
        ("tokenizer_config.json", 16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 11236, "db2139c5b5b7060f8f95150ec70ca2fe7e69e6bf4249e5766df5388bf35977f2"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 104, "300b6105c41a1843653e40be644c3d54e06288b25199373e04143530cc3db366"),
        ("readout.safetensors", 2_089_040, "662e8a26d8016b2d479f1ca66bf64944603316c2b5e074ab7ac3304b8ae045e9"),
        ("model.safetensors", 4_426_555_160, "7269b3260f1106f3443bfdb028a76143be2e679db3f29a31f4dfd1d595f03155"),
    ])
    /// vllm-sr/d3-mini: 4B, noncausal, 2 shards, 9.1 GB.
    public static let d3Mini = D3Package(id: "d3-mini", revision: "df99bf4ca4418bc6908ee68e9b7479af1f3b8800", summary: "4B, noncausal, 2 shards", lowestBits: 4, files: [
        ("config.json", 3090, "8f5f404a71ecc53c4ff26fc42cb4c778ffacfb4c9623f5e2d51245166d6b5057"),
        ("decision_config.json", 5502, "588bc0ac7644479b9adde0498d80b6fb7c576388992564ac67599c05d29add07"),
        ("tokenizer_config.json", 16710, "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 11687, "bc638e17982411f6ad0f524d33d0dc1f0db81ad7995c1bfdf93dba7674df5e48"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 104, "1b1c0d9508ca9703a5f7eabfc70800676e167ad1de1e72ac69f4b9cab1b9272b"),
        ("readout.safetensors", 2_611_280, "d570665c1da72cb9fca7ad7b23a25720eb691362694dd69d4c80c17d7656ed55"),
        ("model.safetensors.index.json", 61898, "613cc71f6441a964b0a87470536f8fb0c639bdd86b0362027c1c2b1a6e0a4a8c"),
        ("model-00001-of-00002.safetensors", 4_973_332_144, "60621cb8c3f90e634b98f0ffaf609159ee2c450630386f09dd5f7fd7938d7598"),
        ("model-00002-of-00002.safetensors", 4_105_283_936, "6189569fbe9245030d7ffb0b60a52268b7386e7a85a57aee1274a5178c1cc53d"),
    ])
    /// vllm-sr/d3-flash: 9B, noncausal, 4 shards, 16.8 GB.
    public static let d3Flash = D3Package(id: "d3-flash", revision: "67e03e1bc157961c582ee7c6a35d9b15fada3dec", summary: "9B, noncausal, 4 shards", lowestBits: 4, files: [
        ("config.json", 3093, "9c3e6eea217964096c7b032285bab6757720a847fbb9d0a04e551d2b1606c0eb"),
        ("decision_config.json", 5502, "0269c72ac055d8149a7a778c477780af361f4c1cde3fd0e5ba9af791453ece18"),
        ("tokenizer_config.json", 16710, "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"),
        ("tokenizer.json", 12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("MODEL_MANIFEST.json", 12193, "abdafb9f4a3e39595a54b7ca977e6bd7a3279c57745231319e3a171a43976e65"),
        ("assets/example-receipt.png", 65918, "b9dbb8b103bacd45f1de824d844a3c07b81d57cb1a7466712ef060ad7dcb3926"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ("NOTICE", 105, "ae7ffb4d788c076d655394f0f116ad4b7de54e3bca9b655df5c669ea5bae74f6"),
        ("readout.safetensors", 4_178_000, "8bbc9a9df4e1b7df85a80a1091977092b938d8d2d2869dfaeb8fd36063cf322f"),
        ("model.safetensors.index.json", 64641, "9ddd9f9ce431ff771d9b37b354ba11aa1b74c18d87c5a48c964da794bd1029ee"),
        ("model-00001-of-00004.safetensors", 4_911_663_824, "2c322016b91b1232c0d7628560164560d06d477a3edc3362714635f0e2f5949c"),
        ("model-00002-of-00004.safetensors", 4_987_839_568, "f769650fb747d85132fb321335af7c71fcf3ba95fd1b1e806447e891cb4b0546"),
        ("model-00003-of-00004.safetensors", 4_954_726_768, "c85a0f2f8df221b7864c74e778d802dc22fe1237fe2fa6ea8b81d7b612800a33"),
        ("model-00004-of-00004.safetensors", 1_931_248_816, "d686ef3f6cdeeaad5eedde9d516c29ed1c90a1a322dd002765732869c11fa269"),
    ])

    /// Every ported package, the default (d3.1-nano) first.
    public static let all = [d31Nano, d3Edge, d3Lite, d3Nano, d3Mini, d3Flash]
}
