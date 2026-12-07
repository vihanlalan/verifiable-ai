# EVM Gas & Cost Report

Assumptions: L1 25.0 gwei, L2 0.1 gwei + $0.02 L1 data/tx, ETH=$3000

| Operation | Gas Used | L1 Cost (USD) | L2 Cost (USD) |
|---|---:|---:|---:|
| Deploy Groth16Verifier | 406,898 | $30.5174 | $0.1421 |
| Deploy FedVerifyJudge | 1,435,031 | $107.6273 | $0.4505 |
| registerClient (0x2B5AD5c4...) | 118,232 | $8.8674 | $0.0555 |
| registerClient (0x6813Eb93...) | 101,132 | $7.5849 | $0.0503 |
| submitUpdate (0x2B5AD5c4...) | 169,868 | $12.7401 | $0.0710 |
| submitUpdateWithSnarkProof (0x6813Eb93...) | 387,712 | $29.0784 | $0.1363 |
| verifyParameterProof(depth=4) | 29,860 | $2.2395 | $0.0290 |
| verifyParameterProof(depth=8) | 35,010 | $2.6258 | $0.0305 |
| verifyParameterProof(depth=12) | 40,100 | $3.0075 | $0.0320 |
| verifyParameterProof(depth=16) | 45,190 | $3.3893 | $0.0336 |
| commitModel | 208,100 | $15.6075 | $0.0824 |
| slashClient (0x6813Eb93...) | 39,786 | $2.9840 | $0.0319 |
