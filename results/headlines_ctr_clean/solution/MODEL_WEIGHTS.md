# Model weights not in git

`solution/model/` of this run is 6.35 GB (40 files, the largest 2.28 GB), above GitHub's 100 MB file limit, so it is kept outside the repository (the full run folder is archived by the team; `predict.py` expects it at `solution/model/`). `superagent verify` and `scripts/score_test.py` check these SHA-256 values.

| file | bytes | sha256 |
|---|---:|---|
| `solution/model/encoders/BAAI--bge-large-en-v1.5/1_Pooling/config.json` | 191 | `e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/config.json` | 779 | `446712fac367857b4b1302762fe1cd7bfa8b3c4b77b4dc5d77c4025407660896` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/config_sentence_transformers.json` | 124 | `940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/model.safetensors` | 1,340,616,616 | `45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/modules.json` | 349 | `84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/sentence_bert_config.json` | 52 | `84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/special_tokens_map.json` | 125 | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/tokenizer_config.json` | 366 | `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3` |
| `solution/model/encoders/BAAI--bge-large-en-v1.5/vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/1_Pooling/config.json` | 190 | `d1caf60c96f5fba2157c0c26b76d80818fad6cf0b8eb5e73ec372ff9818eba5c` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/config.json` | 743 | `094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/config_sentence_transformers.json` | 124 | `940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/model.safetensors` | 133,466,304 | `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/modules.json` | 349 | `84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/sentence_bert_config.json` | 52 | `84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/special_tokens_map.json` | 125 | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/tokenizer_config.json` | 366 | `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3` |
| `solution/model/encoders/BAAI--bge-small-en-v1.5/vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `solution/model/encoders/intfloat--e5-large-v2/1_Pooling/config.json` | 201 | `56c469dba9e31869bb7dfceb9b3d76ac06549d1ba869509d8eb4e8aeb31d62d1` |
| `solution/model/encoders/intfloat--e5-large-v2/config.json` | 616 | `2394ce5c9ffac96c88496de5d7a92f5d3fec1015b9d25f9f85545f13dfd7a269` |
| `solution/model/encoders/intfloat--e5-large-v2/handler.py` | 1,125 | `74ec1aa6eda10fcd70d8b549f274ae0d485188defae585779567dd3508aa3c99` |
| `solution/model/encoders/intfloat--e5-large-v2/model.safetensors` | 1,340,616,616 | `d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a` |
| `solution/model/encoders/intfloat--e5-large-v2/modules.json` | 387 | `c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04` |
| `solution/model/encoders/intfloat--e5-large-v2/sentence_bert_config.json` | 57 | `948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529` |
| `solution/model/encoders/intfloat--e5-large-v2/special_tokens_map.json` | 125 | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| `solution/model/encoders/intfloat--e5-large-v2/tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `solution/model/encoders/intfloat--e5-large-v2/tokenizer_config.json` | 314 | `ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544` |
| `solution/model/encoders/intfloat--e5-large-v2/vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `solution/model/encoders/microsoft--deberta-v3-base/config.json` | 579 | `649f6a1ec33c6bdd9a6486d5c66019d461139e54957073eafe9bbc2d34c75b0b` |
| `solution/model/encoders/microsoft--deberta-v3-base/pytorch_model.bin` | 371,146,213 | `691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33` |
| `solution/model/encoders/microsoft--deberta-v3-base/spm.model` | 2,464,616 | `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd` |
| `solution/model/encoders/microsoft--deberta-v3-base/tokenizer_config.json` | 52 | `3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d` |
| `solution/model/encoders/microsoft--deberta-v3-large/config.json` | 580 | `ddec8b81d079d218ce9e54fc0af5d1d5937d6d53b5d42e70c1f251a1cebc830d` |
| `solution/model/encoders/microsoft--deberta-v3-large/generator_config.json` | 560 | `36956d8ce96c4a9f3acbb43501394c78756f75f491bb7288cff065ad7636e223` |
| `solution/model/encoders/microsoft--deberta-v3-large/pytorch_model.bin` | 873,673,253 | `dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5` |
| `solution/model/encoders/microsoft--deberta-v3-large/spm.model` | 2,464,616 | `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd` |
| `solution/model/encoders/microsoft--deberta-v3-large/tokenizer_config.json` | 52 | `3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d` |
| `solution/model/model.pkl` | 2,278,501,088 | `995370e6a725616bdbb0e4e019baef23a3c13d4fbaa0575b9e97466c2eb73e25` |
