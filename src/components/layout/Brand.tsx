import Image from 'next/image';

export function Mark() {
  return <Image src="/brand/koala-brain-mark.svg" width={128} height={104} alt="" unoptimized />;
}

export function Brand() {
  return (
    <span className="wordmark">
      <Mark />
      Koala Brain
    </span>
  );
}
