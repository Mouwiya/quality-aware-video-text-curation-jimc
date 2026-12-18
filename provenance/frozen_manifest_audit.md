# Frozen manifest verification and redistribution audit

This report distinguishes the **verified identity of the original local experimental inputs** from what is actually released in the JIMC public companion repository.

| Input | Records | Original SHA-256 | Verification | Redistribution status |
| --- | ---: | --- | --- | --- |
| `alignment_10k.csv` | 10,000 | `6eb59eccf56e8f74cd13530b4e239172076fb0f3f4bcaa20f6e23ec3d91521fc` | Local byte hash matches frozen evidence inventory | Raw CSV withheld |
| `quality_10k.csv` | 10,000 | `b2e9d56b32920bdcbad6417e4bb5f7f01a3d6a8eaa554b158641c5554c167c37` | Local byte hash matches frozen evidence inventory | Raw CSV withheld |
| `random_10k.csv` | 10,000 (reported) | `3b5a15849cfd56a7597abe3b943d63adbb7f89fc6f9285bebb2f20b6063d5821` | Frozen inventory only; local file not available for independent byte check | Not released |
| `internal_eval_1k.csv` | 1,000 (reported) | `c59907221dee4e47bdad876bb8b95882dbee182a312e6e4c311fa3ddd666e1bb` | Frozen inventory only; local file not available for independent byte check | Not released |
| `msrvtt_test_1k.csv` | 1,000 (reported) | `52ad21e70856c6aa896ac3ad0d728966f466b15fee1b3404a697b2c668bfea59` | Frozen inventory only; local file not available for independent byte check | Not released |

## Reasons for withholding the two locally verified raw CSVs

The original Alignment-10K and Quality-10K CSVs have columns `sample_rank,videoid,contentUrl,duration,duration_seconds,page_dir,name,status_code,content_type,content_length,final_url,elapsed_ms,local_video_path,frame_dir,alignment,text_quality,quality_score`. They include third-party video URLs and caption text as well as local machine video/frame paths. These raw records are **not suitable for automatic public release** without licensing/privacy/redistribution review.

The SHA-256 matches verify the exact bytes of two available local manifests, **not** public availability of the manifests, video URLs or videos. Exact replay of the archived selections requires the original frozen inputs, and access to the third-party media is independently uncertain.

## Possible future safe release

A de-identified *derived manifest* containing only `videoid`, subset label and derived scores may be feasible after source-provider licensing review. Removing columns changes the file SHA-256, so any such derivative must be labelled **derived and sanitised**, accompanied by its own checksum; it cannot be described as the original frozen CSV. Releasing even video identifiers should be reviewed before publication.

## Manuscript and editorial correspondence

The manuscript's Data Availability statement should refer to the JIMC companion as a release of **scripts and aggregate evidence**, with original split-manifest availability **restricted / pending redistribution review** unless the frozen manifests are separately released. Do not promise that the public repository includes the original split manifest bytes.

The historical original research repository remains unchanged.
