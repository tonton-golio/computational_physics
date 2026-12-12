import type { MetadataRoute } from 'next';
import small from './icon-192.png';
import large from './icon-512.png';

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: 'Koala Brain · Computational Physics',
    short_name: 'Koala Brain',
    start_url: '/',
    background_color: '#000000',
    theme_color: '#000000',
    icons: [small, large].map(({ src, width, height }) => ({
      src,
      sizes: `${width}x${height}`,
      type: 'image/png',
    })),
  };
}
