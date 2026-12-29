using Documenter, SIRGrad
include("performance.jl")

makedocs(;
    sitename = "SIRGrad.jl",
    modules = [SIRGrad],
    authors = "Yolhan Mannes",
    repo = "https://github.com/yolhan83/SIRGrad.jl/blob/{commit}{path}#{line}",
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
        assets = ["assets/performance.css", "assets/performance.js"],
        example_size_threshold = 192 * 1024,
        size_threshold_ignore = ["performance.md"],
        canonical = "https://yolhan83.github.io/SIRGrad.jl", edit_link = "main",
        repolink = "https://github.com/yolhan83/SIRGrad.jl"),
    pages = [
        "Home" => "index.md",
        "Performance" => "performance.md",
        "Tutorials" => [
            "Getting started" => "tutorials/getting_started.md",
            "Second order and sparsity" => "tutorials/second_order_sparse.md",
            "Multithreading" => "tutorials/multithreading.md",
            "Kernels" => "tutorials/kernels.md",
            "Rules" => "tutorials/rules.md",
            "Standalone binaries (juliac)" => "tutorials/juliac.md"
        ],
        "Explanation" => [
            "Architecture" => "explanation/architecture.md",
            "Limitations" => "explanation/limitations.md",
            "Developer guide" => "explanation/developer_guide.md"
        ],
        "API reference" => "reference/api.md"
    ],
    checkdocs = :exports
)

deploydocs(;
    repo = "github.com/yolhan83/SIRGrad.jl", devbranch = "main", push_preview = false)
