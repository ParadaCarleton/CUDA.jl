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
