# sample_data

Evaluation clips from other people. None of them is covered by any licence of
this repository: each keeps the licence below, and the credit has to travel with
copies. Sources and licences were checked on 2026-12-31. The perception output on
these clips has not been characterized, and no labels are included.

## Clips

| File | Scene | Source | Licence | Verdict |
|------|-------|--------|---------|---------|
| `06_warehouse_corner_cctv.mp4` | Real warehouse, elevated corner camera; 60 s, 1920x1080 | NVIDIA Physical AI Smart Spaces, [`Warehouse_026/videos/Camera_0000.mp4`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/blob/main/MTMC_Tracking_2026/test/Warehouse_026/videos/Camera_0000.mp4) (the [dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) calls this scene a real-world capture) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Keep. Identical to the source file |
| `10_bank_tornado_cctv.mp4` | Fixed bank camera during a tornado; 39 s | First National Bank, Mayfield, Kentucky, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:First_National_Bank_Mayfield_CCTV.webm) | Public domain under Commons' automated-CCTV rationale, which is not accepted in every country | Keep. H.264 copy of the WebM |
| `11_warehouse_loading_dock.mp4` | Warehouse loading dock, static shot; 20 s | `domdomegg`, [Amazon warehouse BHX4 loading docks 2](https://commons.wikimedia.org/wiki/File:Amazon_warehouse_BHX4_loading_docks_2.webm) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Keep. Video-only H.264 transcode |
| `16_retailaction_take.mp4` | Shopper takes an item from a shelf; 5 s | [Voxel51/RetailAction](https://huggingface.co/datasets/Voxel51/RetailAction), `data/data_0/rank0_video.mp4`, by Standard Cognition | [Standard.AI Dataset License](https://huggingface.co/datasets/Voxel51/RetailAction/blob/main/LICENSE) | Keep, with [RETAILACTION_NOTICE.txt](RETAILACTION_NOTICE.txt). Redistribution is allowed with that notice; past USD 10,000 of revenue from a product using it, a separate licence is needed |
| `17_retailaction_take_3.mp4` | Same, second sample | RetailAction, `data/data_0/rank0_video-3.mp4` | Same | Same |
| `18_retailaction_take_10.mp4` | Same, third sample | RetailAction, `data/data_0/rank0_video-10.mp4` | Same | Same |

## Originals without an MP4 copy

These are only in `source_originals/`.

| File | Source | Licence | Verdict |
|------|--------|---------|---------|
| `07_shopping_center_entry_corridor_cctv.mpg` | CAVIAR [EnterExitCrossingPaths1cor.mpg](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA2/EnterExitCrossingPaths1cor/EnterExitCrossingPaths1cor.mpg) | CC BY-SA, no version stated | Keep. Identical to the source file |
| `08_shopping_center_entry_front_cctv.mpg` | CAVIAR [EnterExitCrossingPaths1front.mpg](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA2/EnterExitCrossingPaths1front/EnterExitCrossingPaths1front.mpg) | Same | Same |
| `09_shopping_center_assistant_cctv.mpg` | CAVIAR [ShopAssistant1cor.mpg](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA2/ShopAssistant1cor/ShopAssistant1cor.mpg) | Same | Same |
| `13_supermarket_grocery_products.webm` | USDA, [Supermarket Grocery Products](https://commons.wikimedia.org/wiki/File:Supermarket_Grocery_Products_%2813083756734%29.webm) | Public domain (U.S. Department of Agriculture) | Keep. Identical to the source file |
| `14_onestopenter1front.mpg` | CAVIAR [OneStopEnter1front.mpg](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA2/OneStopEnter1front/OneStopEnter1front.mpg) | CC BY-SA, no version stated | Keep. Identical to the source file |
| `15_onestopmovenoenter1front.mpg` | CAVIAR [OneStopMoveNoEnter1front.mpg](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA2/OneStopMoveNoEnter1front/OneStopMoveNoEnter1front.mpg) | Same | Same |

CAVIAR's [dataset page](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/)
asks that its data be acknowledged as coming from the EC Funded CAVIAR
project/IST 2001 37540, <http://homepages.inf.ed.ac.uk/rbf/CAVIAR/>.

The other files in `source_originals/` are the unchanged downloads of clips 10,
11 and 16-18.

## Removed

Removed on 2026-12-31. They are still in the git history.

- 7-Eleven footage of Trayvon Martin.
- Two MERL Shopping clips. Their
  [dataset card](https://huggingface.co/datasets/Voxel51/MERL_Shopping_Dataset)
  allows non-commercial research use only and grants no redistribution.

## Run one through the pipeline

From the repo root, with the perception requirements installed and
`NVIDIA_API_KEY` set in `perception/.env`:

```bash
python -m perception --source sample_data/06_warehouse_corner_cctv.mp4 \
  --zone warehouse_aisle --events person_count,foot_traffic,safety_violation \
  --fps 1 --limit 30 --dump out.jsonl
```

`--dump` writes the events to a file instead of sending them to `automation/`.
Add `--mock` for stub verdicts without an API key.
