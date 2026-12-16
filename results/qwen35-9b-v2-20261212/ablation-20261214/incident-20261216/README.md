# DiamondHill 第 13 個 HWPOISON 頁框

所有時間使用 2026 年 12 月 15 日芝加哥時間。9B 分段解凍探針於 16:47:40 驗收退出。訓練結束後的 MC0 四筆記錄均為 csrow 2、channel 1。MC1 仍為 16。

| 時間 | 頁框 | 頁內偏移 | 原 12 頁清單 |
|---|---|---|---|
| 17:18:37 | 0x3f04fd3 | 0xf00 | 未列入 |
| 17:33:47 | 0x3f04fc3 | 0x380 | 已列入 |
| 18:01:57 | 0x3f04fd7 | 0x280 | 已列入 |
| 18:43:24 | 0x3f04fd3 | 0x3c0 | 未列入 |

新頁對應實體起始位址 0x3f04fd3000。18:43:24 核心曾記錄使用者空間存取 poison 和 dirty LRU page recovered。HardwareCorrupted 為 52 kB。安裝時須以 root 回讀頁旗標，不能單看總數。事後重新比對預熱權重及全參第 800 步權重 SHA256，一致。

## 升級

在 DiamondHill 的 pc 帳號執行。程式只接受已核對的舊版或新版服務及程式摘要，不重新登錄 DIMM，不修改 systemd 的原啟動順序。若服務重啟或核驗失敗，安裝器會嘗試恢復本次變更前的檔案。只會軟離線未標記的頁框，永不清除已標記的頁框。

```bash
cd ~/diamondhill-hwpoison-20261216 &&
sha256sum --strict -c SHA256SUMS &&
sudo /usr/bin/python3 -I -S -B -u ./upgrade-13.py --install &&
/usr/bin/python3 -I -S -B ./check-host-13.py
```

安裝成功時 13 個頁框逐一回讀通過，啟動服務為 enabled、active。更換 DIMM 後應重新核對映射。此服務在 systemd 啟動時套用，無法處理韌體及更早期的開機過程，也無法消除硬體故障。

原實驗封存的 check-host.py 固定核對 12 頁及 MC0=0。新實驗需要使用新檢查器，不能修改舊封簽。新檢查器會拒絕陌生頁框、錯誤的控制器或 channel、計數與日誌不符，以及 PCIe 或 GPU 故障訊號。--events-only 只供安裝前比對事件。
