using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE, LinearAlgebra, Statistics, Plots, Random

const L = 3
const N_BOSONES = 108
const K = 2
const LAMBDA = 1.5
const ENERGIAS_SITIO = [-1.0, 0.0, sqrt(2)]
const REALIZACIONES = 200
const SEMILLA = 42
const T_MIN, T_MAX, N_T = 1e-4, 1e4, 2000
const MAX_ESTADOS_R = 50
const N_CONTROLES = 50
const SALIDA = joinpath(@__DIR__, "..", "output", "window_analysis")

const VENTANAS = [
    (-75.0, 10.0), (-50.0, 10.0), (-25.0, 10.0),
    (0.0, 5.0), (0.0, 10.0), (0.0, 20.0),
    (25.0, 5.0), (25.0, 10.0), (25.0, 20.0), (25.0, 30.0),
    (50.0, 10.0), (75.0, 10.0), (100.0, 10.0),
]

const VENTANAS_R = [(25.0, 5.0), (25.0, 30.0), (0.0, 10.0), (50.0, 10.0), (75.0, 10.0)]

function ipr_por_estado(vectores)
    ipr = zeros(size(vectores, 1))
    @inbounds for estado in axes(vectores, 1), alpha in axes(vectores, 2)
        peso = vectores[estado, alpha]^2
        ipr[estado] += peso^2
    end
    return ipr
end

function supervivencia(vectores, energias, estado, tiempos)
    pesos = vectores[estado, :] .^ 2
    R = zeros(length(tiempos))
    @inbounds for it in eachindex(tiempos)
        re, im = 0.0, 0.0
        for alpha in eachindex(energias)
            s, c = sincos(-energias[alpha] * tiempos[it])
            re += pesos[alpha] * c
            im += pesos[alpha] * s
        end
        R[it] = re^2 + im^2
    end
    return R
end

function main()
    mkpath(SALIDA)
    Random.seed!(SEMILLA)
    rng_muestra = MersenneTwister(SEMILLA + 1)

    basis = get_bosonic_basis(L, N_BOSONES)
    n_estados = length(basis)
    dim_k = binomial(K + L - 1, K)

    E0 = [dot(estado, ENERGIAS_SITIO) for estado in basis]
    N1 = [count(>(0), estado) for estado in basis]  # 1 vertice, 2 borde, 3 interior

    tiempos = collect(10 .^ range(log10(T_MIN), log10(T_MAX), length = N_T))
    tiempos_largos = tiempos .> T_MAX / 10
    estados_por_ventana = Dict(v => findall(i -> abs(E0[i] - v[1]) <= v[2], 1:n_estados) for v in VENTANAS)

    ipr = zeros(n_estados, REALIZACIONES)
    R_promedio = Dict(v => zeros(N_T) for v in VENTANAS_R)
    R_conteo = Dict(v => 0 for v in VENTANAS_R)
    ipr_muestra_R = Dict(v => 0.0 for v in VENTANAS_R)

    for r in 1:REALIZACIONES
        J = goe(dim_k)
        H, _ = build_full_hamiltonian(L, N_BOSONES, K, J, ENERGIAS_SITIO, LAMBDA)
        F = eigen(Hermitian(H))
        ipr[:, r] .= ipr_por_estado(F.vectors)

        # R_i(t) se calcula solo para algunas ventanas
        for v in VENTANAS_R
            estados = estados_por_ventana[v]
            muestra = length(estados) <= MAX_ESTADOS_R ? estados : estados[randperm(rng_muestra, length(estados))[1:MAX_ESTADOS_R]]
            for estado in muestra
                R_promedio[v] .+= supervivencia(F.vectors, F.values, estado, tiempos)
            end
            R_conteo[v] += length(muestra)
            ipr_muestra_R[v] += sum(ipr[muestra, r])
        end
    end

    for v in VENTANAS_R
        R_promedio[v] ./= R_conteo[v]
        ipr_muestra_R[v] /= R_conteo[v]
    end

    ipr_estado = vec(mean(ipr, dims = 2))
    resumen_ventanas = Dict()

    open(joinpath(SALIDA, "resumen_ventanas.csv"), "w") do io
        println(io, "Ec,DeltaE,numero_estados,ipr_promedio,ipr_mediana,R_largo_tiempo")
        for v in VENTANAS
            Ec, DeltaE = v
            estados = estados_por_ventana[v]
            valores = vec(ipr[estados, :])
            R_largo = haskey(R_promedio, v) ? mean(R_promedio[v][tiempos_largos]) : NaN
            resumen_ventanas[v] = (mean_ipr = mean(valores), median_ipr = median(valores), R_largo = R_largo, n = length(estados))
            fila = [Ec, DeltaE, length(estados), mean(valores), median(valores), R_largo]
            println(io, join(fila, ","))
        end
    end

    nombres = ["vertice", "borde", "interior"]
    open(joinpath(SALIDA, "resumen_geometria.csv"), "w") do io
        println(io, "geometria,numero_estados,ipr_promedio,ipr_mediana")
        for clase in 1:3
            estados = findall(==(clase), N1)
            fila = [nombres[clase], length(estados), mean(ipr_estado[estados]), median(ipr_estado[estados])]
            println(io, join(fila, ","))
        end
    end

    vertices = findall(==(1), N1)
    interiores = findall(==(3), N1)
    open(joinpath(SALIDA, "controles_vertices.csv"), "w") do io
        println(io, "estado_vertice,E0,ipr_vertice,ipr_controles_interiores,ratio_vertice_control")
        for vertice in vertices
            orden = sortperm(abs.(E0[interiores] .- E0[vertice]))
            controles = interiores[orden[1:min(N_CONTROLES, length(orden))]]
            ipr_control = mean(ipr_estado[controles])
            ratio = ipr_estado[vertice] / ipr_control
            fila = [join(basis[vertice], " "), E0[vertice], ipr_estado[vertice], ipr_control, ratio]
            println(io, join(fila, ","))
        end
    end

    p3 = plot(xlabel = "t", ylabel = "R(t) promedio", xscale = :log10, yscale = :log10,
              title = "Supervivencia por ventana", size = (900, 600), dpi = 150)
    colores_R = [:royalblue, :darkorange, :forestgreen, :crimson, :purple]
    for (iv, v) in enumerate(VENTANAS_R)
        estados = estados_por_ventana[v]
        etiqueta = "Ec=$(v[1]), DeltaE=$(v[2]) (n=$(length(estados)))"
        plot!(p3, tiempos, R_promedio[v], label = etiqueta, color = colores_R[iv], linewidth = 1.8)
        hline!(p3, [ipr_muestra_R[v]], linestyle = :dash, color = colores_R[iv], label = "")
    end
    savefig(p3, joinpath(SALIDA, "supervivencia_por_ventana.png"))
end

main()
