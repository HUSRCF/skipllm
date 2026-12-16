# 第 16 頁的預防性軟離線

DiamondHill，2026-12-16。事前記錄為 MC0 7 次、MC1 17 次，既有 15 頁已由開機服務驗證。PFN 0x3f04fdb 在 NUMA0 的 memory126，4 KiB 實體頁起始位址為 0x3f04fdb000。它位於 0x3f04fd7 和 0x3f04fdf 之間，納入理由為既有地址間隔。截至 23:25 HKT，本次開機未記錄該頁 UECC。23:31 HKT 複查 19 次開機的日誌後確認，該頁於 2026-12-02 02:05:25 HKT 曾在 MC0 csrow2 channel1 記錄一次 UE，offset 0x540。詳見 [跨開機逐頁統計](memory-history-20261216/pages.tsv)。保留舊的 15 頁錯誤地址清單獨立於 16 頁隔離清單，若新頁在本次開機首次發生 UE，檢查器會要求複核。

執行位置為 DiamondHill 的 pc 帳號。升級會核驗現有服務和程式雜湊、DIMM 身分、機型及 NUMA 配置，透過 soft_offline_page 交給 Linux 遷移或隔離，保留 sysinit 開機服務。不主動讀取目標資料，不強制下線。若提示頁面正忙或 HugeTLB 拒絕，保留錯誤記錄以供檢查。

```bash
cd ~/diamondhill-hwpoison-20261216-16 &&
sha256sum --strict -c SHA256SUMS &&
sudo /usr/bin/python3 -I -S -B -u ./upgrade-16.py --install &&
/usr/bin/python3 -I -S -B ./check-host-16.py
```

部署前查核路徑為 /usr/bin/python3 -I -S -B ./upgrade-16.py。部署後檢查器核對當次開機的 systemd 紀錄和程式雜湊。以 16/16 逐頁回讀作準，僅有 64 kB 總數不足以證明指定頁已隔離。

舊訓練封簽原樣保留。attest16.sh follow 等候原本的訓練及 15 頁驗收結束，已有 complete.json 時不會改寫。若已升級而 15 頁版校驗因版本差異退出，16 頁版會獨立核對權重、資料、曲線和主機再簽收。升級後如需恢復中斷的實驗，先核對 train/train.log 和 train/resume/latest.json，確認沒有同一實驗在跑，再用 resume-16.sh。未升級時使用原先的 15 頁流程。
