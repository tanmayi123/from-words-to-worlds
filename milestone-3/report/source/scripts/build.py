import re, sys
W = sys.argv[1]
src = open(W + "/main_body.tex").read()

B = {
 "rombach": "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, ``High-resolution image synthesis with latent diffusion models,'' in \\emph{Proc. CVPR}, 2022.",
 "radford": "A. Radford \\emph{et al.}, ``Learning transferable visual models from natural language supervision,'' in \\emph{Proc. ICML}, 2021.",
 "song": "J. Song, C. Meng, and S. Ermon, ``Denoising diffusion implicit models,'' in \\emph{Proc. ICLR}, 2021.",
 "ho": "J. Ho and T. Salimans, ``Classifier-free diffusion guidance,'' arXiv preprint arXiv:2207.12598, 2022.",
 "devlin": "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, ``BERT: Pre-training of deep bidirectional transformers for language understanding,'' in \\emph{Proc. NAACL}, 2019.",
 "raffel": "C. Raffel \\emph{et al.}, ``Exploring the limits of transfer learning with a unified text-to-text transformer,'' \\emph{JMLR}, vol.~21, no.~140, pp.~1-67, 2020.",
 "lincoco": "T.-Y. Lin \\emph{et al.}, ``Microsoft COCO: Common objects in context,'' in \\emph{Proc. ECCV}, 2014.",
 "ren": "S. Ren, K. He, R. Girshick, and J. Sun, ``Faster R-CNN: Towards real-time object detection with region proposal networks,'' in \\emph{Proc. NeurIPS}, 2015.",
 "minderer": "M. Minderer \\emph{et al.}, ``Simple open-vocabulary object detection with vision transformers,'' in \\emph{Proc. ECCV}, 2022.",
 "heusel": "M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, ``GANs trained by a two time-scale update rule converge to a local Nash equilibrium,'' in \\emph{Proc. NeurIPS}, 2017.",
 "chong": "M. J. Chong and D. Forsyth, ``Effectively unbiased FID and Inception Score and where to find them,'' in \\emph{Proc. CVPR}, 2020.",
 "binkowski": "M. Bi\\'nkowski, D. J. Sutherland, M. Arbel, and A. Gretton, ``Demystifying MMD GANs,'' in \\emph{Proc. ICLR}, 2018.",
 "jayasumana": "S. Jayasumana, S. Ramalingam, A. Veit, D. Glasner, A. Chakrabarti, and S. Kumar, ``Rethinking FID: Towards a better evaluation metric for image generation,'' in \\emph{Proc. CVPR}, 2024.",
 "salimans": "T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen, ``Improved techniques for training GANs,'' in \\emph{Proc. NeurIPS}, 2016.",
 "linvqa": "Z. Lin \\emph{et al.}, ``Evaluating text-to-visual generation with image-to-text generation,'' in \\emph{Proc. ECCV}, 2024.",
 "zhang": "R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, ``The unreasonable effectiveness of deep features as a perceptual metric,'' in \\emph{Proc. CVPR}, 2018.",
 "lu": "C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu, ``DPM-Solver++: Fast solver for guided sampling of diffusion probabilistic models,'' arXiv preprint arXiv:2211.01095, 2022.",
 "holm": "S. Holm, ``A simple sequentially rejective multiple test procedure,'' \\emph{Scand. J. Statist.}, vol.~6, no.~2, pp.~65-70, 1979.",
 "schuirmann": "D. J. Schuirmann, ``A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability,'' \\emph{J. Pharmacokinet. Biopharm.}, vol.~15, no.~6, pp.~657-680, 1987.",
 "bolhuis": "P. G. Bolhuis, D. Chandler, C. Dellago, and P. L. Geissler, ``Transition path sampling: Throwing ropes over rough mountain passes, in the dark,'' \\emph{Annu. Rev. Phys. Chem.}, vol.~53, pp.~291-318, 2002.",
 "lichen": "M. Li and S. Chen, ``Critical windows: Non-asymptotic theory for feature emergence in diffusion models,'' in \\emph{Proc. ICML}, 2024.",
 "biroli": "G. Biroli, T. Bonnaire, V. de Bortoli, and M. M\\'ezard, ``Dynamical regimes of diffusion models,'' \\emph{Nat. Commun.}, vol.~15, Art.~no.~9957, 2024.",
 "sclocchi": "A. Sclocchi, A. Favero, and M. Wyart, ``A phase transition in diffusion models reveals the hierarchical nature of data,'' \\emph{Proc. Natl. Acad. Sci. USA}, vol.~122, no.~1, 2025.",
 "hu": "E. J. Hu \\emph{et al.}, ``LoRA: Low-rank adaptation of large language models,'' in \\emph{Proc. ICLR}, 2022.",
 "ruiz": "N. Ruiz, Y. Li, V. Jampani, Y. Pritch, M. Rubinstein, and K. Aberman, ``DreamBooth: Fine tuning text-to-image diffusion models for subject-driven generation,'' in \\emph{Proc. CVPR}, 2023.",
 "linfocal": "T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Doll\\'ar, ``Focal loss for dense object detection,'' in \\emph{Proc. ICCV}, 2017.",
 "liu": "Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, ``A ConvNet for the 2020s,'' in \\emph{Proc. CVPR}, 2022.",
 "hessel": "J. Hessel, A. Holtzman, M. Forbes, R. Le Bras, and Y. Choi, ``CLIPScore: A reference-free evaluation metric for image captioning,'' in \\emph{Proc. EMNLP}, 2021.",
 "karras": "T. Karras, M. Aittala, T. Aila, and S. Laine, ``Elucidating the design space of diffusion-based generative models,'' in \\emph{Proc. NeurIPS}, 2022.",
 "sabour": "A. Sabour, S. Fidler, and K. Kreis, ``Align your steps: Optimizing sampling schedules in diffusion models,'' in \\emph{Proc. ICML}, 2024.",
 "pndm": "L. Liu, Y. Ren, Z. Lin, and Z. Zhao, ``Pseudo numerical methods for diffusion models on manifolds,'' in \\emph{Proc. ICLR}, 2022.",
 "szegedy": "C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, ``Rethinking the Inception architecture for computer vision,'' in \\emph{Proc. CVPR}, 2016.",
 "lintrailing": "S. Lin, B. Liu, J. Li, and X. Yang, ``Common diffusion noise schedules and sample steps are flawed,'' in \\emph{Proc. WACV}, 2024.",
}
body = src.split("\\twocolumn[", 1)[1]
order = []
for m in re.finditer(r"\\cite\{([^}]*)\}", body):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in order: order.append(k)
missing = [k for k in order if k not in B]; unused = [k for k in B if k not in order]
assert not missing, missing
print("cited", len(order), "unused", unused)
bib = "\\begin{thebibliography}{99}\n\\footnotesize\n" + "\n".join(f"\\bibitem{{{k}}} {B[k]}" for k in order) + "\n\\end{thebibliography}"
open(W + "/main.tex", "w").write(src.replace("%BIBLIOGRAPHY%", bib))
