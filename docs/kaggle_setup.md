# Phase 6 Kaggle setup

Use the private Kaggle notebook with the pinned T4 image and Internet on. The notebook starts one T4 worker, verifies the development-only inputs, and uses the reviewed campaign and checkpoint registry. The original Colab archive remains the base revision. The separate deployment overlay contains the Kaggle storage adapter and its integration with the campaign.

## Launch

1. Attach the private reviewed source, verified development bundle, verified campaign recovery and Phase 6 Kaggle deployment inputs. Their required files are `reviewed-source.b64.txt`, `development.bundle`, `campaign-recovery.bundle`, `reviewed-kaggle-overlay-v5.b64.txt` and `kaggle-phase6-launcher-v5.txt`.
2. Run **Configuration** and **Automated preparation** in [the Kaggle notebook](../notbooks/phase_6_training_kaggle.ipynb). Confirm private backup readback passed and inspect the resume epoch. Check the [private dataset quota](https://www.kaggle.com/settings/account#quotas) when usage changes. The capacity gate reserves space for retained checkpoint versions.
3. Set `RUN_CAMPAIGN = True`, rerun Configuration and run **Campaign execution**. Use one session per backup prefix. The configured prefix `tp-p6-v1` keeps the full dataset names within Kaggle’s 50-character title limit. Keep the same prefix after a restart. Review the report and its digest when the campaign reaches a scientific approval gate.

## Rebuild deployment inputs

Use the exact original reviewed base and the unchanged development and campaign recovery inputs. Package the four deployment files with `tar -cf phase6-overlay.tar src/training/campaign.py src/training/runner.py src/training/kaggle_backup.py src/training/kaggle_campaign.py`. Base64-encode the tar to `reviewed-kaggle-overlay-v5.b64.txt` and copy `scripts/kaggle_phase6.py` to `kaggle-phase6-launcher-v5.txt`. Review the deployment diff, record the SHA-256 of the tar and launcher and update the two deployment digests in Configuration. Attach the two files as a private Kaggle dataset.
