# DiamondHill 固定 12 頁軟隔離

此目錄對應 2026-12-15 重啟後的 DiamondHill。原 12 個 PFN 來自前次已驗收清單，NUMA 0 有 4 個，NUMA 1 有 8 個。此次的 PCI SERR 未提供新的記憶體頁位址，清單沒有擴大。硬體錯誤仍須另行處理。

## 安裝及驗收

在 DiamondHill 的 `~/diamondhill-hwpoison-20261215` 執行。需要 root 權限才能離線記憶體頁、讀取頁旗標與建立系統服務。

```bash
cd ~/diamondhill-hwpoison-20261215
/usr/bin/python3 -I -S -B ./test-service.py
sudo /usr/bin/python3 -I -S -B -u ./diamondhill-hwpoison.py --install
/usr/bin/python3 -I -S -B ./check-installed.py
```

安裝器只允許在本次已核對的開機 ID 首次登錄。它記下 32 個記憶體插槽資料的摘要，將服務和程式安裝到系統盤的 root 專用位置。若已存在不同內容則停止。啟用後立即啟動服務，因此正常情況下無須先跑單次腳本。獨立的 `restore-12.py` 僅能處理這次已核實開機的 12 頁。

* 程式位於 `/usr/local/sbin/diamondhill-hwpoison`，以系統 Python 隔離模式執行。
* 系統服務位於 `/etc/systemd/system/diamondhill-hwpoison.service`，由 `sysinit.target` 拉起，在一般系統服務前執行。使用者家目錄和訓練盤不參與開機執行。
* DIMM 摘要位於 `/etc/diamondhill-hwpoison.dimm-sha256`。若機器、BIOS、DIMM 資訊、NUMA 記憶體區塊或頁面大小改變，服務會報錯。變動後應重新核對實體位址。不能只更新摘要來迴避檢查。
* 逐頁讀取 `/proc/kpageflags`，已帶 `HWPOISON` 的頁面跳過。其他頁面僅使用 `soft_offline_page`，先嘗試一次，失敗頁最多再重試兩次。未使用強制隔離、未改核心參數。只有回讀 12/12 通過且第二次獨立驗證成功才算服務成功。
* 這個方法在核心啟動、systemd 接手後重新隔離，無法覆蓋韌體與更早的核心階段。服務失敗會留下錯誤，系統仍可繼續開機。沒有自動啟動訓練。

## 開機後查驗

```bash
systemctl is-enabled diamondhill-hwpoison.service
systemctl status --no-pager diamondhill-hwpoison.service
journalctl -b -u diamondhill-hwpoison.service --no-pager
sudo /usr/bin/python3 -I -S -B -u /usr/local/sbin/diamondhill-hwpoison --verify
grep HardwareCorrupted /proc/meminfo
```

正常應為 enabled、active (exited)、Verified HWPOISON 12/12。12 個 4 KiB 頁合計 48 KiB，系統總值還可能含其他頁。若上述檢查未過，暫緩恢復高負載，先看服務日誌。

若更換 DIMM，請先執行 `sudo systemctl disable --now diamondhill-hwpoison.service` 停用開機重套。停用不會撤銷本次開機的隔離。未提供自動解除已隔離記憶體頁的功能。

Linux 核心說明了[軟隔離的遷移行為與限制](https://docs.kernel.org/admin-guide/sysctl/vm.html#enable-soft-offline)，以及[逐頁旗標](https://docs.kernel.org/admin-guide/mm/pagemap.html)的編號。開機順序參見 [systemd.special](https://www.freedesktop.org/software/systemd/man/256/systemd.special.html)。
