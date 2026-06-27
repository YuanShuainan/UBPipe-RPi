# 使用 systemd 托管 Stage1

仓库提供 `systemd/ubpipe-stage1.service.example`。修改用户名和项目路径后：

```bash
sudo cp systemd/ubpipe-stage1.service.example /etc/systemd/system/ubpipe-stage1.service
sudo systemctl daemon-reload
sudo systemctl enable --now ubpipe-stage1.service
```

查看：

```bash
systemctl status ubpipe-stage1.service
journalctl -u ubpipe-stage1.service -f
```

在线候选复选期间需要频繁切换 Stage1 模型，建议暂时停用固定服务，改用 `remote_stage1_manager.py`。最终配置确定后，再交给 systemd 长期托管。
