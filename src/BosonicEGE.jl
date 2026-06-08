module BosonicEGE

using LinearAlgebra
using Combinatorics

export get_bosonic_basis, build_EGE_matrix, build_H0_matrix, build_full_hamiltonian, goe, gue

"""
    get_bosonic_basis(l::Int, m::Int) -> Vector{Vector{Int}}

Base de Fock para `m` bosones en `l` sitios.
"""
function get_bosonic_basis(l::Int, m::Int)
    raw_basis = Vector{Int}[]
    iindices = zeros(Int, l)

    function pos2indices!(iV::Int, kDeg::Int, iIndices::Vector{Int})
        jVar = iV - 1
        kDegNext = kDeg - iIndices[iV]
        if jVar > 1
            for jDeg = 0:kDegNext
                iIndices[jVar] = jDeg
                pos2indices!(jVar, kDegNext, iIndices)
            end
        else
            iIndices[1] = kDegNext
            push!(raw_basis, copy(iIndices[1:end]))
        end
    end

    iV = l
    for iz = 0:m
        iindices[iV] = iz
        pos2indices!(iV, m, iindices)
    end

    return raw_basis
end

"""
    mydist(v, w, lniv) -> Int

Distancia de Hamming generalizada entre dos estados de Fock.
"""
function mydist(v::Vector{Int}, w::Vector{Int}, lniv::Int)
    return sum(abs.(v .- w))
end

"""
    bPsiKPsiNdag(psiK, psiN, lniv) -> (Vector{Int}, Float64)

Elemento de matriz del operador de aniquilación de k-cuerpos: ⟨ψ_k|a⋯a|ψ_N⟩.
Devuelve el estado residual y el coeficiente bosónico.
"""
function bPsiKPsiNdag(psiK::Vector{Int}, psiN::Vector{Int}, lniv::Int)
    cc = 0.0
    psiRet = zero(psiK)

    for ll = 1:lniv
        wri = psiN[ll] - psiK[ll]
        psiRet[ll] = wri

        if wri < 0
            return psiN, 0.0
        end

        if psiN[ll] > 0
            cc += log(binomial(psiN[ll], wri))
        end
    end
    return psiRet, exp(cc / 2)
end

"""
    build_EGE_matrix(lniv, npart, kpart, vv) -> (Matrix, Vector)

Hamiltoniano de muchos cuerpos en el Embedded Gaussian Ensemble.
- `lniv`: sitios (L)
- `npart`: bosones (N)
- `kpart`: rango de interacción (k)
- `vv`: matriz aleatoria de k-cuerpos (dimensión D_k × D_k)

Devuelve la matriz hamiltoniana y la base de N partículas.
"""
function build_EGE_matrix(lniv::Int, npart::Int, kpart::Int, vv::AbstractMatrix)
    basis_n = get_bosonic_basis(lniv, npart)
    basis_k = get_bosonic_basis(lniv, kpart)

    Nn = length(basis_n)
    Nk = length(basis_k)

    @assert size(vv) == (Nk, Nk) "La matriz J debe tener tamaño ($Nk × $Nk)"

    hEGE = zeros(eltype(vv), Nn, Nn)

    for i = 1:Nn
        vi = basis_n[i]
        for j = i:Nn
            vj = basis_n[j]

            mydist(vi, vj, lniv) > 2 * kpart && continue

            sum_elem = zero(eltype(vv))

            for r = 1:Nk
                vr = basis_k[r]
                wir, coeff1 = bPsiKPsiNdag(vr, vi, lniv)
                coeff1 == 0.0 && continue

                for s = 1:Nk
                    vs = basis_k[s]
                    wjs, coeff2 = bPsiKPsiNdag(vs, vj, lniv)
                    coeff2 == 0.0 && continue

                    if wir == wjs
                        sum_elem += coeff1 * coeff2 * vv[r, s]
                    end
                end
            end

            hEGE[i, j] = sum_elem
            hEGE[j, i] = conj(sum_elem)
        end
    end

    return hEGE, basis_n
end

"""
    build_H0_matrix(lniv, basis, site_energies) -> Matrix

Construye el hamiltoniano no interactuante H₀ (diagonal).
- `lniv`: número de sitios (L)
- `basis`: base de Fock (Vector{Vector{Int}})
- `site_energies`: energías de sitio ε = [ε₁, ε₂, ..., εₗ]

Para cada estado |n₁, n₂, ..., nₗ⟩, la energía es:
E⁽⁰⁾ = Σᵢ nᵢ εᵢ
"""
function build_H0_matrix(lniv::Int, basis::Vector{Vector{Int}}, site_energies::Vector{<:Real})
    @assert length(site_energies) == lniv "site_energies debe tener longitud $lniv"
    
    dim_H = length(basis)
    H0 = zeros(Float64, dim_H, dim_H)
    
    for i = 1:dim_H
        state = basis[i]
        E0 = dot(state, site_energies)
        H0[i, i] = E0
    end
    
    return H0
end

"""
    build_full_hamiltonian(lniv, npart, kpart, vv, site_energies, lambda) -> (Matrix, Vector)

Construye el hamiltoniano completo H = H₀ + λV.
- `lniv`: sitios (L)
- `npart`: bosones (N)
- `kpart`: rango de interacción (k)
- `vv`: matriz aleatoria de k-cuerpos (dimensión D_k × D_k)
- `site_energies`: energías de sitio ε = [ε₁, ε₂, ..., εₗ]
- `lambda`: parámetro de acoplamiento λ

Devuelve la matriz hamiltoniana total y la base de N partículas.
"""
function build_full_hamiltonian(lniv::Int, npart::Int, kpart::Int, 
                                vv::AbstractMatrix, 
                                site_energies::Vector{<:Real},
                                lambda::Real)
    V, basis = build_EGE_matrix(lniv, npart, kpart, vv)
    H0 = build_H0_matrix(lniv, basis, site_energies)
    
    H = H0 + lambda * V
    
    return H, basis
end

function goe(n::Int)
    v = randn(n, n)
    return (v + v') / sqrt(2.0)
end

function gue(n::Int)
    v = randn(ComplexF64, n, n)
    return (v + v') / sqrt(2.0)
end

end
