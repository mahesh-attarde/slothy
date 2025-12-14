start:
add rax, rbx
sub rcx, rdx
imul rsi, rdi

mov r8, r9
mov [rsi], rax
mov rax, [rdi]

vpxor xmm0, xmm1, xmm2
vpaddd xmm3, xmm4, xmm5
vpmulld xmm6, xmm3, xmm7
vpsraq 1, xmm0, xmm1
end: