using Logging

"""Run `interfere` when the cache reports that it reads an entry, as another process could."""
struct InterfereOnRead{F} <: Logging.AbstractLogger
    interfere::F
end
Logging.min_enabled_level(::InterfereOnRead) = Logging.Debug
Logging.shouldlog(::InterfereOnRead, args...) = true
Logging.handle_message(logger::InterfereOnRead, args...; kwargs...) = logger.interfere()

@testset "ptxas output cache" begin
    mktempdir() do cache
        mktempdir() do scratch
            output = joinpath(scratch, "kernel.cubin")
            runs = Ref(0)
            assemble() = (runs[] += 1; write(output, "image $(runs[])"))
            compile(key; now=time()) = read(CUDACore.cached_ptxas(assemble, cache, key, output; now), String)

            @test compile(["ptxas", "--gpu-name", "sm_89", "ptx"]) == "image 1"
            rm(output)
            @test compile(["ptxas", "--gpu-name", "sm_89", "ptx"]) == "image 1"
            @test runs[] == 1
            # an entry emptied by a concurrent deletion is assembled again
            entry = only(readdir(cache; join=true))
            write(entry, "")
            @test compile(["ptxas", "--gpu-name", "sm_89", "ptx"]) == "image 2"
            @test filesize(entry) > 0
            # an entry deleted between the lookup and the copy is assembled again
            pruning = InterfereOnRead(() -> rm(entry; force=true))
            @test Logging.with_logger(() -> compile(["ptxas", "--gpu-name", "sm_89", "ptx"]), pruning) == "image 3"
            @test filesize(entry) > 0
            # and so is one that another reader's `touch` then recreated empty
            emptying = InterfereOnRead(() -> write(entry, ""))
            @test Logging.with_logger(() -> compile(["ptxas", "--gpu-name", "sm_89", "ptx"]), emptying) == "image 4"
            @test filesize(entry) > 0
            runs[] = 1

            # any part of the key, or a different split of the same characters, is a new entry
            @test compile(["ptxas", "--gpu-name", "sm_90", "ptx"]) == "image 2"
            @test compile(["ptxas", "--gpu-name", "sm_90p", "tx"]) == "image 3"
            @test length(readdir(cache)) == 3

            # a miss deletes the entries unused for over 30 days
            @test compile(["new"]; now=time() + 31 * 24 * 60 * 60) == "image 4"
            @test length(readdir(cache)) == 1

            # a failed run leaves no entry
            @test_throws ErrorException CUDACore.cached_ptxas(() -> error("ptxas failed"), cache, ["bad"], output)
            @test length(readdir(cache)) == 1
        end
    end
end

@testset "ptxas cache text" begin
    ptx = """
        .version 8.0
        .file 1 "/home/user/.julia/packages/CUDACore/AAAA/src/a.jl"
        .visible .entry k()
        {
            .loc 1 10 5
            ret;
        }
        """
    shifted = replace(ptx, "AAAA" => "BBBB", ".loc 1 10 5" => ".loc 1 20 9")
    function text(asm::AbstractString, opts::AbstractVector{<:AbstractString}=String[];
                  ignores_lines::Bool=CUDACore.ptxas_cache_ignores_lines)::String
        return CUDACore.ptxas_cache_text(asm, opts; ignores_lines)
    end
    # off: the full text is the key
    @test text(ptx; ignores_lines=false) == ptx
    @test text(ptx; ignores_lines=false) != text(shifted; ignores_lines=false)
    # on: moved lines and a new package folder give one key, and every other line stays
    @test text(ptx; ignores_lines=true) == text(shifted; ignores_lines=true)
    @test text(ptx; ignores_lines=true) == ".version 8.0\n.visible .entry k()\n{\n    ret;\n}\n"
    # a change to an instruction is still a new key
    @test text(replace(ptx, "ret;" => "exit;"); ignores_lines=true) != text(ptx; ignores_lines=true)
    inline_ptx = replace(ptx, "    ret;" => "    /* Inline comment.\n    .loc 1 10 5 */ ret;")
    @test text(inline_ptx; ignores_lines=true) !=
          text(replace(inline_ptx, "ret;" => "exit;"); ignores_lines=true)
    shared_line = replace(ptx, ".loc 1 10 5\n    ret;" => ".loc 1 10 5 ret;")
    @test text(shared_line; ignores_lines=true) !=
          text(replace(shared_line, "ret;" => "exit;"); ignores_lines=true)
    inlined = replace(ptx, ".loc 1 10 5" => ".loc 1 10 5, function_name .debug_str+16, inlined_at 1 20 9")
    @test text(inlined; ignores_lines=true) == text(ptx; ignores_lines=true)
    # The debug sections repeat the line numbers and file names as bytes.
    section(line::Integer)::String = """
        \t.section\t.debug_info
        \t{
        .b32 .debug_abbrev                      // Offset Into Abbrev. Section
        \$L__info_string0:
        .b8 $line                                  // DW_AT_call_line
        .b8 125                                 // string offset=0 ; foo{Int64}
        \t}
        """
    @test text(ptx * section(2); ignores_lines=true) == text(ptx; ignores_lines=true)
    @test text(ptx * section(2); ignores_lines=true) == text(shifted * section(42); ignores_lines=true)
    @test text(section(2) * ptx * section(2); ignores_lines=true) == text(ptx; ignores_lines=true)
    names = """
        .section .debug_str {
        info_string0:
            .b8 102 // f

            .b8 111, 111, 0
        }
        """
    @test text(ptx * names; ignores_lines=true) == text(ptx; ignores_lines=true)
    @test text(ptx * names; ignores_lines=true) ==
          text(ptx * replace(names, "102 // f" => "103 // g"); ignores_lines=true)
    @test text(ptx * section(2); ignores_lines=false) != text(ptx * section(42); ignores_lines=false)
    @test text(ptx * section(2), ["-g"]; ignores_lines=true) != text(ptx * section(42), ["-g"]; ignores_lines=true)
    # a section with any other line stays in the key
    odd_section(line::Integer)::String = replace(section(line), "\$L__info" => "ret; \$L__info")
    @test text(ptx * odd_section(2); ignores_lines=true) != text(ptx * odd_section(42); ignores_lines=true)
    section_boundary = """
        .section .debug_str
        {
            .b8 65, 0 }
        .visible .global .u32 counter = 7;
        .section .debug_abbrev {
            .b8 0
        }
        """
    changed_global = replace(section_boundary, "counter = 7" => "counter = 8")
    @test text(ptx * section_boundary; ignores_lines=true) !=
          text(ptx * changed_global; ignores_lines=true)
    # Full device debug info keeps the lines, including flags from an options file.
    for opts in (["--device-debug"], ["-g"], ["--options-file", "debug.flags"],
                 ["-optf=debug.flags"])
        @test text(ptx, opts; ignores_lines=true) == ptx
        @test text(ptx, opts; ignores_lines=true) != text(shifted, opts; ignores_lines=true)
    end
    mktemp() do executable, _
        ptxas = Cmd([executable])
        opts = ["--generate-line-info"]
        without_lines = text(ptx; ignores_lines=true)
        exact_key = CUDACore.ptxas_cache_key(ptxas, opts, without_lines; ignores_lines=false)
        approx_key = CUDACore.ptxas_cache_key(ptxas, opts, ptx; ignores_lines=true)
        @test exact_key == [executable, string(mtime(executable)), only(opts), without_lines]
        @test approx_key != exact_key
        @test approx_key == CUDACore.ptxas_cache_key(ptxas, opts, shifted; ignores_lines=true)
    end
    preference = CUDACore.Preferences.load_preference(CUDACore, "ptxas_cache_ignores_lines", false)
    @test CUDACore.ptxas_cache_ignores_lines === preference
    @test CUDACore.ptxas_cache_text(ptx, String[]) == text(ptx; ignores_lines=preference)
end
