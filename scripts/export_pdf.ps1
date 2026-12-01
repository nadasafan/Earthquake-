param([string[]]$Docs)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    foreach ($d in $Docs) {
        $full = (Resolve-Path $d).Path
        $doc = $word.Documents.Open($full, $false, $true)
        $pdf = [System.IO.Path]::ChangeExtension($full, ".pdf")
        $doc.SaveAs([ref]$pdf, [ref]17)
        $pages = $doc.ComputeStatistics(2)
        $doc.Close([ref]$false)
        Write-Output "$pdf pages=$pages"
    }
} finally {
    $word.Quit()
}
