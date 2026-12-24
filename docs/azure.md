# Hosting on Azure for Students

**Paused on 24 December 2026:** Azure for Students did not accept our accounts.

An always-on server on Azure App Service, plan **Basic B1 (Linux)**, paid from the student credit.
Render (`docs/hosting.md`) stays as the free fallback. Checked on Microsoft's pages on 24 December 2026.

| | |
|---|---|
| Credit | [$100 for 12 months](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0170p/), for full-time students, verified by school email |
| B1 | [1 core, 1.75 GB memory, 10 GB disk](https://azure.microsoft.com/en-us/pricing/details/app-service/linux/) |
| Price | [$13.14 a month](https://learn.microsoft.com/en-us/answers/questions/5605657/web-app-database-on-linux) in a Microsoft Q&A answer that names no region. Step 2 reads the price of yours |
| How long $100 lasts | about 7 months at that price. A second app in the same plan costs nothing more |
| Always On | [included from Basic](https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/azure-subscription-service-limits). Without it, the app stops after 20 idle minutes |
| When the credit or the 12 months end | [Azure disables the subscription](https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/azurestudents-subscription-disabled) and the site goes offline. No charge unless you upgrade to pay-as-you-go. Do not upgrade |
| Regions | [about five, different for each person](https://learn.microsoft.com/en-us/answers/questions/5826596/my-subscription-is-restricted-to-certain-regions-i) |
| Container registry | not needed: the code goes up as a ZIP |

Measured here in Microsoft's own Python 3.13 image, limited to 1 core and 1.75 GB: 13 s to start, p50
0.20 s and p95 0.20 s for one visitor, p50 1.0 s for four at once, 419 MB of memory after the test. That
leaves about 1.3 GB on paper for a second app; Azure's own overhead on B1 takes a part we have not measured.

## 1. Tools and sign-in (PowerShell)

```powershell
winget install -e --id Microsoft.AzureCLI
```

Close PowerShell, open it again, then:

```powershell
az login
az account show --query name -o tsv
az rest --method get --url "https://management.azure.com/subscriptions/{subscriptionId}?api-version=2022-12-01" --query subscriptionPolicies
```

Go on only if the name is **Azure for Students** and `spendingLimit` is **On**.

## 2. Region and price

```powershell
az policy assignment list --query "[].{name:displayName,params:parameters}" -o json
```

Use a region from the allowed list. The same list is in the portal under Policy > Assignments > *Allowed
resource deployment regions*. Then read its price per hour, and multiply it by 730 for a month:

```powershell
$loc = "<region>"
$f = "serviceName eq 'Azure App Service' and armRegionName eq '$loc' and priceType eq 'Consumption'"
(Invoke-RestMethod ("https://prices.azure.com/api/retail/prices?`$filter=" + [uri]::EscapeDataString($f))).Items |
  Where-Object skuName -eq "B1" | Select-Object productName, retailPrice, unitOfMeasure
```

## 3. Budget alert, before creating anything

[Portal](https://portal.azure.com) > **Subscriptions** > Azure for Students > **Budgets** > **Add**: monthly,
$20, alert at 80% of actual cost, your email. A budget only sends an email. The stop is the credit itself.
In PowerShell, `az` can make a budget but not its email alert.

## 4. Create the server and upload

```powershell
$g = "fairflag-rg"; $plan = "fairflag-plan"; $app = "fairflag-<your name>"
az provider register -n Microsoft.Web --wait
az group create -n $g -l $loc
az appservice plan create -g $g -n $plan -l $loc --is-linux --sku B1
az webapp create -g $g -p $plan -n $app --runtime "PYTHON:3.13" --https-only true --startup-file "gunicorn api_server:app --bind 0.0.0.0:8000 --workers 1 --threads 2 --timeout 120"
az webapp config set -g $g -n $app --always-on true --ftps-state Disabled
az webapp config appsettings set -g $g -n $app --settings MODEL_VERSION=v3-int8 FEEDBACK_ENABLED=false SCM_DO_BUILD_DURING_DEPLOYMENT=true
python hosting/package_azure.py
az webapp deploy -g $g -n $app --src-path azure.zip --type zip --timeout 1800000
```

Open `https://<app>.azurewebsites.net` (newer apps may get a longer address: `az webapp show -g $g -n $app
--query defaultHostName -o tsv`). Logs: `az webapp log tail -g $g -n $app`. To update the site, run the last two
commands again.

## Switch it off

```powershell
az group delete -n fairflag-rg
```

This deletes the server and every other app in the same group, and the spending ends. **Stopping** the app is
[not enough](https://learn.microsoft.com/en-us/answers/questions/2261084/stopping-of-app-services-for-cost-saving-effort): the plan is billed until it is deleted.
