# Running the paper experiments on the National Research Platform (NRP)

Colab stops a session after about 12 hours. The paper run needs about 4 days, so it can
instead run as a Kubernetes **Job** in your NRP namespace. The Job keeps running with your
computer off, restarts itself if its server is rebooted, and resumes from the saved runs.

The commands below are for **Windows PowerShell**. Replace `fgcu-llm-ais` if you use another
namespace. Nothing here costs money.

## A. One-time setup (about 20 minutes)

1. **Install kubectl.** Open PowerShell and run:

   ```powershell
   winget install -e --id Kubernetes.kubectl
   ```

   Close PowerShell and open it again, then check: `kubectl version --client`.

2. **Install the login plugin.** NRP's config file only works with the kubelogin plugin:

   ```powershell
   winget install -e --id int128.kubelogin
   ```

   (Alternatives: `choco install kubelogin`, or `kubectl krew install oidc-login`.)

   kubectl looks for the plugin as `kubectl-oidc_login`, but winget installs it as `kubelogin`.
   Open a new PowerShell and make a copy with the expected name:

   ```powershell
   $link = (Get-Command kubelogin).Source
   $exe = @((Get-Item $link).Target)[0]; if (-not $exe) { $exe = $link }
   Copy-Item $exe (Join-Path (Split-Path $link) "kubectl-oidc_login.exe")
   kubectl plugin list
   ```

   The last command should list a path ending in `kubectl-oidc_login.exe`. Without this step,
   kubectl fails with `unknown command "oidc-login" for "kubectl"`.

3. **Get your NRP config file.** Signed in at https://nrp.ai with the same FGCU login as
   before, open https://nrp.ai/config ("Download Config File"). Then move it to the right place:

   ```powershell
   mkdir $HOME\.kube -Force
   Move-Item $HOME\Downloads\config $HOME\.kube\config -Force
   ```

   The file must be called exactly `config`, with no extension. If Windows saved it as
   `config.yaml` or `config.txt`, use that name in the first path. Close PowerShell and open
   it again before the next step.

4. **Check access to your namespace:**

   ```powershell
   kubectl get pods -n fgcu-llm-ais
   ```

   The first time, a browser window opens for the NRP sign-in. `No resources found` means it works. An error saying you are not allowed means your account
   is not yet a user of the namespace; ask in the NRP chat.

5. **Store your LLM token as a secret** (it is never written into any file in the repository):

   ```powershell
   notepad $HOME\token.txt
   ```

   Paste the token from https://nrp.ai/llmtoken, save, close Notepad, then:

   ```powershell
   kubectl create secret generic nrp-llm-token -n fgcu-llm-ais --from-file=NRP_LLM_TOKEN=$HOME\token.txt
   Remove-Item $HOME\token.txt
   ```

6. **Create the results volume** (5 GB of persistent storage):

   ```powershell
   kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/pvc.yaml
   ```

## B. Move the Colab results to NRP (optional, saves the runs already done)

Skip this section to start from zero. Never run Colab and the Job at the same time.

1. In Colab, click **Runtime → Disconnect and delete runtime**.
2. In Google Drive, open `llm-clonalg-results/paper_nrp_gpt-oss/` and download `runs.jsonl` and
   `llm_cache.jsonl` into your Downloads folder.
3. Start the helper pod, wait until it is ready, and copy the two files:

   ```powershell
   kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/files-pod.yaml
   kubectl wait -n fgcu-llm-ais --for=condition=Ready pod/llm-clonalg-files --timeout=300s
   kubectl exec -n fgcu-llm-ais llm-clonalg-files -- mkdir -p /data/paper_nrp_gpt-oss
   cd $HOME\Downloads
   kubectl cp runs.jsonl fgcu-llm-ais/llm-clonalg-files:/data/paper_nrp_gpt-oss/runs.jsonl
   kubectl cp llm_cache.jsonl fgcu-llm-ais/llm-clonalg-files:/data/paper_nrp_gpt-oss/llm_cache.jsonl
   kubectl delete pod -n fgcu-llm-ais llm-clonalg-files
   ```

   Run `kubectl cp` from the folder that holds the files (as above): Windows drive letters such
   as `C:` confuse it.

## C. Start the Job

```powershell
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/job.yaml
```

## D. Check on it (any time, from any computer with the config file)

```powershell
kubectl get pods -n fgcu-llm-ais
kubectl logs -n fgcu-llm-ais job/llm-clonalg-paper --tail=5
```

- `Running` in the first command means it is working. Every 5 minutes the log adds a line such as
  `2026-12-24 10:00:00 runs 412/2520 llm ok=8950 failed=0 retries=0 avg=38s cached=1830`.
- To watch the log live, use `kubectl logs -f ...` and press Ctrl+C to stop watching (this
  does not stop the Job).
- `Completed` means it has finished. `Error` followed by a new pod means it is retrying.
- To stop it: `kubectl delete job -n fgcu-llm-ais llm-clonalg-paper` (saved runs stay on the volume).

## E. When it has finished: copy the results back

```powershell
kubectl delete job -n fgcu-llm-ais llm-clonalg-paper
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/files-pod.yaml
kubectl wait -n fgcu-llm-ais --for=condition=Ready pod/llm-clonalg-files --timeout=300s
kubectl exec -n fgcu-llm-ais llm-clonalg-files -- python -c "import shutil; shutil.make_archive('/tmp/paper_results', 'zip', '/data/paper_nrp_gpt-oss')"
cd $HOME\Downloads
kubectl cp fgcu-llm-ais/llm-clonalg-files:/tmp/paper_results.zip paper_results.zip
kubectl delete pod -n fgcu-llm-ais llm-clonalg-files
```

`paper_results.zip` holds `runs.jsonl` and `llm_cache.jsonl`. The tables and figures are built
from `runs.jsonl` with `python -m llm_clonalg report --profile paper --out <folder>`, or by
uploading the files to the Drive folder and running the Colab notebook with the `paper`
profile (it skips every finished run and goes straight to the tables).

Once the results are safe, free the storage:

```powershell
kubectl delete pvc -n fgcu-llm-ais llm-clonalg-results
```

## F. Sensitivity study (after the paper run has finished)

Start this only when the paper Job shows `Completed` and this branch is merged into `main`
(the Job installs the code from `main`). It uses the same token and storage, and writes to
`/data/sensitivity_nrp_gpt-oss`:

```
kubectl delete job -n fgcu-llm-ais llm-clonalg-paper
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/job-sensitivity.yaml
kubectl logs -n fgcu-llm-ais job/llm-clonalg-sensitivity --tail=3
```

It runs 6 LLM-CLONALG settings (rho = 1 and 5, r_max = 0.25 and 1, memory m = 0 and 10)
on f1, f3, f10, and f15 at D = 10, 15 runs each: about 16,200 LLM queries (1.5 to 2.5 days).
Copy the results back as in section E, replacing `paper_nrp_gpt-oss` with `sensitivity_nrp_gpt-oss`.

## G. Multi-model study (CEC 2027)

One Job runs LLM-CLONALG with four models hosted by NRP (`gpt-oss`, `qwen`, `gemma`, and
`deepseek`) on f1, f3, f10, and f15 at D = 10, 30 runs each: 5,400 queries per model, 21,600 in
total. It uses a new problem instance and new seeds, so it shares no run with the journal paper.
The analysis plan is at the top of `llm_clonalg/models_study.py`.

Start it. The first command creates the storage volume again if you deleted it, and changes
nothing if it still exists:

```powershell
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/pvc.yaml
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/job-models.yaml
```

After about 10 minutes, look at the check lines, one per model:

```powershell
kubectl logs -n fgcu-llm-ais job/llm-clonalg-models | Select-String "check:|error|Traceback"
```

Check progress at any time (each model reports every 10 minutes):

```powershell
kubectl logs -n fgcu-llm-ais job/llm-clonalg-models --tail=8
```

When `kubectl get pods -n fgcu-llm-ais` shows `Completed`, copy the results back:

```powershell
kubectl delete job -n fgcu-llm-ais llm-clonalg-models
kubectl apply -n fgcu-llm-ais -f https://raw.githubusercontent.com/lndecastro/LLM-CLONALG/main/k8s/files-pod.yaml
kubectl wait -n fgcu-llm-ais --for=condition=Ready pod/llm-clonalg-files --timeout=300s
kubectl exec -n fgcu-llm-ais llm-clonalg-files -- python -c "import shutil; shutil.make_archive('/tmp/cec2027_results', 'zip', '/data/cec2027')"
cd $HOME\Downloads
kubectl cp fgcu-llm-ais/llm-clonalg-files:/tmp/cec2027_results.zip cec2027_results.zip
kubectl delete pod -n fgcu-llm-ais llm-clonalg-files
```

The controls need no LLM and take under a minute on a laptop. Then build the tables and the figure:

```
python -m llm_clonalg run --profile models-controls --out results/cec2027-controls
python -m llm_clonalg report-models --root results/cec2027 --controls results/cec2027-controls --out results/cec2027-report
```
