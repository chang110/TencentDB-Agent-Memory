#requires -Version 7.0
<#
.SYNOPSIS
  tdai-embed 启停 / 状态 / Windows 计划任务管理（仅操作 embed_server.py 进程，不触碰 Hindsight）。
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('start', 'stop', 'restart', 'status', 'install-task', 'uninstall-task', 'task-status')]
    [string]$Action,
    [string]$DeployDir = (Join-Path $env:USERPROFILE '.tdai-embed'),
    [string]$PythonExe = (Join-Path $env:USERPROFILE '.hindsight\venv\Scripts\python.exe'),
    [string]$TaskName = 'tdai-embed',
    [int]$WaitSeconds = 150
)
$ErrorActionPreference = 'Stop'
$ServerScript = Join-Path $DeployDir 'embed_server.py'
$ConfigPath   = Join-Path $DeployDir 'config.json'

function Get-EmbedProcesses {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'embed_server\.py' })
}

function Get-EmbedPort {
    if (-not (Test-Path -LiteralPath $ConfigPath)) { throw "找不到配置文件: $ConfigPath" }
    $cfg = Get-Content -Raw -LiteralPath $ConfigPath | ConvertFrom-Json
    if (-not $cfg.port) { return 18099 }
    return [int]$cfg.port
}

function Get-Health([int]$Port, [int]$TimeoutSec = 2) {
    try {
        return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec $TimeoutSec -ErrorAction Stop
    } catch {
        return $null
    }
}

function Wait-Healthy([int]$Port, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do {
        $h = Get-Health -Port $Port
        if ($h -and $h.ready -eq $true) { return $h }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)
    return $null
}

function Show-Health($h, [int]$Port) {
    if ($h -and $h.ready -eq $true) {
        Write-Output ("[ok] tdai-embed 就绪 http://127.0.0.1:{0} model={1} dims={2} device={3} buckets={4} uptime={5:n1}s" -f $Port, $h.model, $h.dimensions, $h.device, ($h.buckets -join ','), [double]$h.uptime_s)
    } elseif ($h) {
        Write-Output ("[..] 服务已监听但未就绪: status={0} ready={1} error={2}" -f $h.status, $h.ready, $h.error)
    } else {
        Write-Output ("[--] http://127.0.0.1:{0}/health 无响应" -f $Port)
    }
}

switch ($Action) {
    'status' {
        $Port = Get-EmbedPort
        $procs = Get-EmbedProcesses
        if ($procs.Count -eq 0) { Write-Output '[--] 没有运行中的 embed_server.py 进程' }
        else { $procs | Select-Object ProcessId, ParentProcessId, Name, CommandLine | Format-Table -AutoSize | Out-String | Write-Output }
        Show-Health (Get-Health -Port $Port) $Port
    }

    'start' {
        if (-not (Test-Path -LiteralPath $ServerScript)) { throw "找不到服务脚本: $ServerScript" }
        if (-not (Test-Path -LiteralPath $ConfigPath)) { throw "找不到配置文件: $ConfigPath" }
        if (-not (Test-Path -LiteralPath $PythonExe)) { throw "找不到 Python: $PythonExe" }
        $Port = Get-EmbedPort
        $h = Get-Health -Port $Port
        if ($h -and $h.ready -eq $true) {
            Write-Output '[=] 已在运行，无需重复启动'
            Show-Health $h $Port
            return
        }
        $old = Get-EmbedProcesses
        if ($old.Count -gt 0) {
            Write-Output ("[!] 已有 embed_server.py 进程 (PID {0}) 但健康检查未就绪，请用 restart/stop" -f (($old | ForEach-Object ProcessId) -join ','))
            Show-Health $h $Port
            return
        }
        $outLog = Join-Path $DeployDir 'stdout.log'
        $errLog = Join-Path $DeployDir 'stderr.log'
        $q = [char]34
        $p = Start-Process -FilePath $PythonExe -ArgumentList @("$q$ServerScript$q", '--config', "$q$ConfigPath$q") -WorkingDirectory $DeployDir -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
        Write-Output ("[..] 已启动 python launcher PID={0}，等待 NPU 模型就绪（最长 {1}s）..." -f $p.Id, $WaitSeconds)
        $h2 = Wait-Healthy -Port $Port -Seconds $WaitSeconds
        Show-Health $h2 $Port
        if (-not ($h2 -and $h2.ready -eq $true)) {
            Write-Output "启动失败或超时，请查看 $DeployDir\embed-server.log / stderr.log"
            exit 1
        }
    }

    'stop' {
        $procs = Get-EmbedProcesses
        if ($procs.Count -eq 0) { Write-Output '[=] 没有运行中的 embed_server.py 进程'; return }
        foreach ($pr in $procs) {
            try { Stop-Process -Id $pr.ProcessId -Force -ErrorAction Stop; Write-Output ("[ok] 已停止 PID {0}" -f $pr.ProcessId) }
            catch { if (Get-Process -Id $pr.ProcessId -ErrorAction SilentlyContinue) { Write-Output ("[!] 停止 PID {0} 失败: {1}" -f $pr.ProcessId, $_.Exception.Message) } }
        }
        for ($i = 0; $i -lt 20 -and (Get-EmbedProcesses).Count -gt 0; $i++) { Start-Sleep -Milliseconds 250 }
        if ((Get-EmbedProcesses).Count -gt 0) { Write-Output '[!] 仍有残留进程，请手动检查'; exit 1 }
    }

    'restart' {
        & $PSCommandPath stop -DeployDir $DeployDir -PythonExe $PythonExe
        Start-Sleep -Milliseconds 500
        & $PSCommandPath start -DeployDir $DeployDir -PythonExe $PythonExe -WaitSeconds $WaitSeconds
    }

    'install-task' {
        $user = if ($env:USERDOMAIN) { "$env:USERDOMAIN\$env:USERNAME" } else { $env:USERNAME }
        $q = [char]34
        $arg = "$q$ServerScript$q --config $q$ConfigPath$q"
        # 计划任务用 pythonw.exe 启动，避免登录时弹出控制台窗口；手动 start 仍用 python.exe hidden。
        $taskPython = $PythonExe
        if ([IO.Path]::GetFileName($PythonExe) -ieq 'python.exe') {
            $cand = Join-Path ([IO.Path]::GetDirectoryName($PythonExe)) 'pythonw.exe'
            if (Test-Path -LiteralPath $cand) { $taskPython = $cand }
        }
        $schedAction = New-ScheduledTaskAction -Execute $taskPython -Argument $arg -WorkingDirectory $DeployDir
        $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
        $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
        Register-ScheduledTask -TaskName $TaskName -Action $schedAction -Trigger $trigger -Settings $settings -Principal $principal -Description 'tdai-embed: OpenAI-compatible embedding service on Intel NPU (OpenVINO) for DSH memory-core' -Force | Out-Null
        Write-Output ("[ok] 已注册登录自启计划任务 {0} (用户 {1}，登录时启动 {2})" -f $TaskName, $user, $ServerScript)
    }

    'uninstall-task' {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction Stop
        Write-Output ("[ok] 已删除计划任务 {0}" -f $TaskName)
    }

    'task-status' {
        $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction Stop
        $info = Get-ScheduledTaskInfo -TaskName $TaskName
        [pscustomobject]@{
            TaskName     = $t.TaskName
            State        = $t.State
            LastRunTime  = $info.LastRunTime
            LastResult   = $info.LastTaskResult
            NextRunTime  = $info.NextRunTime
            Execute      = $t.Actions[0].Execute
            Arguments    = $t.Actions[0].Arguments
            WorkingDir   = $t.Actions[0].WorkingDirectory
        } | Format-List | Out-String | Write-Output
    }
}
