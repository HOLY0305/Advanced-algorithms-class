# 模型连接检查（2026-11-27）

## 本机端口

在当前PowerShell进程只读查询TCP监听：

- 127.0.0.1:18028：无监听。
- 127.0.0.1:38028：无监听。

向http://127.0.0.1:18028/health发起3秒HTTP请求，失败类型为HttpRequestException；没有收到HTTP状态码。未读取或打印API Key。

## 既有SSH转发路径

本次尝试使用的既有转发形式：

ssh -p 2223 -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18028:127.0.0.1:38028 huanghonglin@172.31.224.189

认证结果：远端返回“Permission denied (publickey,password)”，转发未建立。失败记录：[ssh2.err.log](ssh2.err.log)。

已停止本次尝试启动的SSH进程；未更改SSH配置、Windows持久环境变量或远端服务。
