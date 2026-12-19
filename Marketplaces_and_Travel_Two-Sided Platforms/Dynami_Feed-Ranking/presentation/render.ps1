$p=New-Object -ComObject PowerPoint.Application; $f=(Resolve-Path "Dynamic_Feed_Ranking.pptx").Path; $d=Join-Path (Get-Location) "render"
Remove-Item "$d\*" -Force -ErrorAction SilentlyContinue
$pr=$p.Presentations.Open($f,$true,$false,$false); $pr.Export($d,"PNG",1280,720); $pr.Close(); $p.Quit()
